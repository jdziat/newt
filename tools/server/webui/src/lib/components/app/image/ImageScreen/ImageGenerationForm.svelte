<script lang="ts">
	import {
		EVALUATION_KEY,
		readEvaluation,
		resolveTrainingModel
	} from '$lib/services/diffusion-training';
	import { Upload, X, Loader2, ImagePlus, Square, ChevronDown, ChevronUp } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import Label from '$lib/components/ui/label/label.svelte';
	import Textarea from '$lib/components/ui/textarea/textarea.svelte';
	import * as Select from '$lib/components/ui/select';
	import { Checkbox } from '$lib/components/ui/checkbox';
	import { imageStore, isImageGenerating } from '$lib/stores/image-generation.svelte';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import { toast } from 'svelte-sonner';
	import { generationLimits, clampToBound } from '$lib/stores/generation-limits.svelte';
	import { generationPrefill } from '$lib/stores/generation-prefill.svelte';
	import { onMount } from 'svelte';

	// ── INPUT CLAMPS, AGAINST THE SERVER'S OWN BOUNDS (P2-5) ─────────────────
	//
	// `steps=9999` was accepted by this form, left Generate enabled, and went out
	// on the wire. `min`/`max` on a number input constrain the spinner, not typed
	// text -- they were decoration. These are read from /v1/images/status, so the
	// form clamps to what THIS server enforces rather than to a constant baked
	// into a bundle that may be older than the binary serving it.
	let limits = $derived(generationLimits.image);
	// What was clamped, and to what. Silently changing a value under the user is
	// its own defect; the note says which field moved and where it landed.
	let clampNote = $state<string | null>(null);

	function clampField(
		label: string,
		next: unknown,
		b: { min: number; max: number },
		previous: number
	): number {
		const { value, clamped } = clampToBound(next, b, previous);
		if (clamped) {
			clampNote = `${label} must be between ${b.min} and ${b.max}; set to ${value}.`;
		} else if (clampNote?.startsWith(label)) {
			clampNote = null;
		}
		return value;
	}

	// ── P2-9: PREVIEWS AND PROGRESS ARE TWO SWITCHES, NOT ONE ────────────────
	//
	// The "Preview" checkbox was bound to `stream`, and `stream` is what carries
	// the SSE PROGRESS events. So turning previews off -- or having them turned
	// off automatically on a host with no TAESD -- also threw away the progress
	// bar, the step counter, the elapsed clock and the ETA, which is exactly the
	// "a slow render looks like a hung one" defect P2-1 exists to fix.
	//
	// `stream` is now always on. The checkbox controls `preview_interval`, which
	// the server honours independently (0 = progress only).
	let livePreview = $state(true);
	// null means "not asked yet"; only a definite `false` disables the control.
	let previewUnavailable = $derived(generationLimits.previewAvailable === false);
	let previewOn = $derived(livePreview && !previewUnavailable);

	// UNCHECKED, NOT JUST DISABLED (review finding 11). The caption said "no
	// preview decoder on this server" beside a box that was still ticked, which
	// reads as "on, but broken" rather than "off". `previewOn` already gated the
	// request, so this was cosmetic -- and a control whose appearance contradicts
	// its own caption is exactly the class of small dishonesty this phase is about.
	$effect(() => {
		if (previewUnavailable && livePreview) livePreview = false;
	});

	onMount(() => {
		void generationLimits.refresh();
	});

	let prompt = $state('');
	let negativePrompt = $state('');
	let size = $state('512x512');
	let sizeExplicit = $state(false);
	let steps = $state(20);
	let cfgScale = $state(7.0);
	let stepsExplicit = $state(false);
	let cfgExplicit = $state(false);
	let defaultsReady = $state(false);
	// Defaults travel with the resident model row; a late status response for a
	// different model cannot supply settings independently of that identity.
	$effect(() => {
		if (!defaultsReady || diffusionModelsStore.modelLoading) return;
		const defaults = diffusionModelsStore.loadedImageModel?.generation_defaults;
		if (!defaults) return;
		if (!sizeExplicit && defaults.width && defaults.height) {
			const recommended = `${defaults.width}x${defaults.height}`;
			if (sizes.some((option) => option.value === recommended)) size = recommended;
		}
		if (
			!stepsExplicit &&
			Number.isSafeInteger(defaults.steps) &&
			defaults.steps > 0 &&
			defaults.steps <= limits.steps.max
		)
			steps = defaults.steps;
		if (
			!cfgExplicit &&
			Number.isFinite(defaults.cfg_scale) &&
			defaults.cfg_scale >= 0 &&
			defaults.cfg_scale <= limits.cfgScale.max
		)
			cfgScale = defaults.cfg_scale;
	});
	let seed = $state(-1);
	let sampler = $state<'euler' | 'euler_ancestral'>('euler');
	let eta = $state(1);
	let isKrea2 = $derived(
		diffusionModelsStore.loadedImageModel?.architecture?.toLowerCase() === 'krea2'
	);
	let showAdvanced = $state(false);
	let denoiseTileSize = $state(0);
	let generating = $derived(isImageGenerating());

	// ── TWEAK AND REGENERATE (P2-11) ─────────────────────────────────────────
	//
	// One action on any past generation lands its exact settings here, INCLUDING
	// THE SEED, ready to modify. That is the iteration loop; without the seed it
	// is just a prompt box with history.
	//
	// Applied on mount and consumed as it is read, so it cannot re-apply over an
	// edit the user made after navigating away and back. A random-seed render
	// (`seedKnown: false`) prefills everything else and says the seed is not
	// reproducible rather than filling in a -1 that looks like a value.
	let prefillNote = $state<string | null>(null);
	let evaluationLoading = $state(false);

	onMount(() => {
		const prefill = generationPrefill.take('image');
		defaultsReady = true;
		if (!prefill) return;

		prompt = prefill.prompt;
		negativePrompt = prefill.negativePrompt;
		if (prefill.size) {
			size = prefill.size;
			sizeExplicit = true;
		}
		if (Number.isSafeInteger(prefill.steps) && prefill.steps > 0) {
			steps = prefill.steps;
			stepsExplicit = true;
		}
		if (Number.isFinite(prefill.cfgScale) && prefill.cfgScale >= 0) {
			cfgScale = prefill.cfgScale;
			cfgExplicit = true;
		}
		seed = prefill.seedKnown ? prefill.seed : -1;
		// Review finding 12: tiled denoising changes the render, so a prefill
		// that dropped it was not "the exact settings".
		denoiseTileSize = prefill.denoiseTileSize;
		sampler = prefill.sampler ?? 'euler';
		eta = prefill.sampler === 'euler_ancestral' ? (prefill.eta ?? 1) : 1;
		// OPEN THE ADVANCED SECTION. The seed lives behind that disclosure, so a
		// reused seed that lands there while it is collapsed is a value the user
		// was told about and cannot see or change -- which is the opposite of
		// "ready to modify".
		showAdvanced = true;

		const seedPart = prefill.seedKnown
			? `Settings and seed ${prefill.seed} loaded from an earlier generation. Change anything and generate again.`
			: 'Settings loaded from an earlier generation. That render used a random seed, so it cannot be reproduced exactly.';
		// Review finding 9, image half: an img2vid-style conditioned render is a
		// video concern, but the same silence would be wrong here if the record
		// ever carries the flag. Say it rather than let the user assume.
		const condPart = prefill.imageConditioned
			? ' That render was conditioned on an uploaded image, which is not stored — re-attach it or the result will differ.'
			: '';
		prefillNote = seedPart + condPart;
	});

	const sizes = [
		{ value: '256x256', label: '256 x 256' },
		{ value: '512x512', label: '512 x 512' },
		{ value: '768x768', label: '768 x 768' },
		{ value: '1024x1024', label: '1024 x 1024' },
		{ value: '512x768', label: '512 x 768 (Portrait)' },
		{ value: '768x512', label: '768 x 512 (Landscape)' },
		{ value: '1024x768', label: '1024 x 768 (Landscape)' },
		{ value: '768x1024', label: '768 x 1024 (Portrait)' },
		{ value: '768x1376', label: '768 x 1376 (Portrait)' },
		{ value: '1376x768', label: '1376 x 768 (Landscape)' }
	];

	// ── Reference images (upload / drop / paste), BOUNDED BY THE MODEL ──────
	//
	// THE CONTROL EXISTS ONLY WHERE THE MODEL HAS A PATH FOR IT. /v1/images/edits
	// refuses a text-to-image-only architecture with HTTP 400
	// `unsupported_operation`, and before Task 4 it answered HTTP 500 instead --
	// which is what a user got on 2026-09-05 by attaching a reference while
	// Krea-2-Turbo was loaded. Offering a control the server will refuse is the
	// defect; the capability block served with each model is the fix, so `caps`
	// decides both WHETHER the control is rendered and HOW MANY slots it has.
	//
	// Same accept rules as the video form's conditioning frame: raster
	// allow-list (an SVG is a document, not pixels) and a wire-size cap.
	const MAX_IMAGE_BYTES = 12 * 1024 * 1024;
	const ACCEPTED_IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/bmp'];

	interface ReferenceImage {
		/** Stable key for the keyed each; removing slot 1 must not re-mount slot 2. */
		id: number;
		b64: string;
		name: string;
		mime: string;
	}

	let modelCaps = $derived(diffusionModelsStore.loadedImageCapabilities);

	// ── LoRA selection, BOUNDED BY THE MODEL (Task 22) ──────────────────────
	//
	// Same rule as the reference control above: the dropdown exists only where
	// the server can honour it. Merging is done at LOAD time, so a model whose
	// load path has no merge hook answers a `lora` field with HTTP 400 -- and
	// an adapter trained against another architecture matches no tensor and
	// would render the base model. `capabilities.lora` and the per-row
	// `lora_compatible` are the server's own answers to both questions, so the
	// list here is exactly what the server will accept.
	//
	// 'none' is a real choice, not an empty state: it sends no `lora` field,
	// which the server reads as "reload the clean model".
	const LORA_NONE = 'none';
	let selectedLora = $state(LORA_NONE);
	let loraScale = $state(1);
	let compatibleLoras = $derived(diffusionModelsStore.compatibleLoras);
	let loraAvailable = $derived(modelCaps.lora === true && compatibleLoras.length > 0);
	onMount(() => {
		let raw: string | null = null;
		try {
			raw = sessionStorage.getItem(EVALUATION_KEY);
		} catch {
			return;
		}
		const evaluation = readEvaluation(raw);
		if (!evaluation) return;
		evaluationLoading = true;
		void (async () => {
			prefillNote = 'Loading the model and adapter selected for evaluation…';
			await diffusionModelsStore.fetchModels();
			const target = resolveTrainingModel(diffusionModelsStore.imageModels, evaluation.model);
			if (!target) {
				prefillNote =
					'Evaluation model is no longer available. Return to training and choose a valid run.';
				return;
			}
			if (diffusionModelsStore.loadedImageModel?.id !== target.id)
				await diffusionModelsStore.loadModel(target.id);
			if (diffusionModelsStore.error) {
				prefillNote = diffusionModelsStore.error;
				return;
			}
			await diffusionModelsStore.fetchModels();
			const adapter = diffusionModelsStore.compatibleLoras.find(
				(m) => m.path === evaluation.adapter || m.id === evaluation.adapter
			);
			if (!adapter) {
				prefillNote =
					'Evaluation adapter is unavailable or incompatible. Return to training and choose another checkpoint.';
				return;
			}
			prompt = evaluation.prompt;
			seed = evaluation.seed;
			selectedLora = adapter.id;
			loraScale = evaluation.strength;
			showAdvanced = true;
			prefillNote = `Evaluation settings loaded: ${target.id}, ${adapter.id}, strength ${evaluation.strength}, seed ${evaluation.seed}. Review settings before generating.`;
			try {
				sessionStorage.removeItem(EVALUATION_KEY);
			} catch {
				/* optional storage */
			}
		})()
			.catch((error) => {
				prefillNote = error instanceof Error ? error.message : 'Unable to prepare evaluation';
			})
			.finally(() => {
				evaluationLoading = false;
			});
	});

	let selectedLoraLabel = $derived(
		compatibleLoras.find((l) => l.id === selectedLora)?.id ?? 'None'
	);

	// THE MODEL CHANGED UNDER A PENDING SELECTION. A LoRA staged for a Krea-2
	// model is refused by the server the moment a FLUX model is loaded, so the
	// selection is dropped when it leaves the compatible list -- and announced,
	// because silently un-selecting something the user chose is its own defect.
	$effect(() => {
		if (selectedLora === LORA_NONE) return;
		if (compatibleLoras.some((l) => l.id === selectedLora)) return;
		const dropped = selectedLora;
		selectedLora = LORA_NONE;
		toast.info(
			`LoRA "${dropped}" cleared: it does not fit ${
				diffusionModelsStore.loadedImageModel?.id ?? 'the loaded model'
			}`
		);
	});

	/** The `lora` field for a request, or undefined for "run the clean model". */
	function loraField() {
		if (!loraAvailable || selectedLora === LORA_NONE) return undefined;
		return { name: selectedLora, scale: loraScale };
	}

	// ── REFERENCE SLOTS CAN DEPEND ON THE SELECTED ADAPTER ──────────────────
	//
	// Krea-2 is text-to-image only until an IN-CONTEXT adapter is merged into
	// it, and merging happens when a request is sent -- so the loaded model's
	// published capabilities say `edit: false` at exactly the moment the user
	// needs the reference control to exist. The LoRA ROW carries
	// `lora_in_context` (read from the GGUF at scan, no load required), which is
	// the server's own answer to "would this adapter give the model
	// references?", so the slots follow the SELECTION.
	//
	// This does not weaken anything: the server enforces on the MERGED state and
	// answers a named 400 if the adapter turns out not to give references (no
	// vision tower beside the model, say). What it avoids is a control that can
	// never appear because appearing requires the request it gates.
	//
	// The cap is the server's published maximum for an in-context Krea-2 model.
	const IN_CONTEXT_MAX_REFERENCE_IMAGES = 4;
	let selectedLoraRow = $derived(
		selectedLora === LORA_NONE ? null : (compatibleLoras.find((l) => l.id === selectedLora) ?? null)
	);
	let referenceAdapterSelected = $derived(
		loraAvailable && selectedLoraRow?.lora_in_context === true
	);
	let caps = $derived(
		referenceAdapterSelected && modelCaps.max_reference_images < IN_CONTEXT_MAX_REFERENCE_IMAGES
			? { ...modelCaps, edit: true, max_reference_images: IN_CONTEXT_MAX_REFERENCE_IMAGES }
			: modelCaps
	);

	// ── THE SLIDER CANNOT REACH THE DEGENERATE CASE ─────────────────────────
	//
	// Below `lora_min_scale` an in-context adapter stops EDITING the reference
	// and copies it verbatim -- the render comes back with the reference's own
	// background, colours and pose, and the prompt's elements appear only around
	// it. A user whose first reaction to "the reference dominates" is to drag the
	// strength DOWN makes it strictly worse, which is the trap this closes.
	//
	// THE NUMBER COMES FROM THE SERVER ROW, never from a constant here: the
	// server owns the measurement and publishes it, so the control and the
	// response cannot disagree about where the floor is. No row, no floor.
	let loraMinScale = $derived(
		referenceAdapterSelected && typeof selectedLoraRow?.lora_min_scale === 'number'
			? selectedLoraRow.lora_min_scale
			: 0
	);
	// Clamping the BOUND value, not just the input's `min`: switching from a
	// style adapter at 0.3 to an in-context one must lift the value, not leave
	// the slider showing a number below its own minimum.
	$effect(() => {
		if (loraMinScale > 0 && loraScale < loraMinScale) loraScale = loraMinScale;
	});

	let refImages = $state<ReferenceImage[]>([]);
	let refImageError = $state<string | null>(null);
	let refFileInput = $state<HTMLInputElement | null>(null);
	let refNextId = 0;
	let refSlotsFree = $derived(Math.max(0, caps.max_reference_images - refImages.length));

	// ── THE MODEL CHANGED UNDER A PENDING REFERENCE ──────────────────────────
	//
	// Loading a text-to-image-only model while references are attached would
	// otherwise leave them staged for a request the server is guaranteed to
	// refuse. They are dropped and the drop is ANNOUNCED -- silently discarding
	// something the user attached is its own defect. The narrowing case (four
	// references, then a model that takes one) truncates rather than clears,
	// keeping the slots the new model can still use.
	$effect(() => {
		if (refImages.length === 0) return;
		const limit = caps.edit ? caps.max_reference_images : 0;
		if (refImages.length <= limit) return;
		const modelName = diffusionModelsStore.loadedImageModel?.id ?? 'This model';
		// The adapter is the usual reason on Krea-2: the slots came from the
		// SELECTED in-context LoRA, so deselecting it takes them away again, and
		// "this model is text-to-image only" would not tell the user what they
		// just did.
		const lostAdapter = modelCaps.edit === false && !referenceAdapterSelected;
		refImages = refImages.slice(0, limit);
		refImageError = null;
		toast.info(
			limit === 0
				? lostAdapter
					? `Reference images cleared: ${modelName} takes them only with an in-context LoRA selected`
					: `Reference images cleared: ${modelName} is text-to-image only`
				: `Reference images trimmed to ${limit}: ${modelName} accepts ${limit}`
		);
	});

	/**
	 * Validate and stage one file into the next free slot. Returns false when it
	 * was rejected, so a multi-file drop stops at the first bad member rather
	 * than reporting one error per file.
	 */
	function acceptRefFile(file: File): boolean {
		refImageError = null;
		if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
			refImageError = file.type
				? `${file.type} cannot be used as a reference. Attach a PNG, JPEG, WebP or BMP.`
				: 'That file has no recognisable type. Attach a PNG, JPEG, WebP or BMP.';
			return false;
		}
		if (file.size > MAX_IMAGE_BYTES) {
			refImageError = `That image is ${(file.size / 1024 / 1024).toFixed(1)} MB; the limit is ${MAX_IMAGE_BYTES / 1024 / 1024} MB.`;
			return false;
		}
		const id = refNextId++;
		const name = file.name || 'pasted image';
		const mime = file.type;
		const reader = new FileReader();
		reader.onload = () => {
			const result = reader.result as string;
			const b64 = result.includes('base64,') ? result.split('base64,')[1] : result;
			// Re-checked on ARRIVAL, not only on acceptance: the read is async, so
			// the model (or another concurrent read) may have taken the last slot
			// while this file was being decoded.
			if (refImages.length >= caps.max_reference_images) return;
			refImages = [...refImages, { id, b64, name, mime }];
		};
		reader.onerror = () => {
			refImageError = 'That image could not be read.';
		};
		reader.readAsDataURL(file);
		return true;
	}

	/** Stage as many of `files` as there are free slots; say so when full. */
	function acceptRefFiles(files: File[]) {
		if (files.length === 0) return;
		if (!caps.edit) return;
		if (refSlotsFree === 0) {
			toast.info(
				`All ${caps.max_reference_images} reference slot${caps.max_reference_images === 1 ? '' : 's'} are full. Remove one first.`
			);
			return;
		}
		for (const file of files.slice(0, refSlotsFree)) {
			if (!acceptRefFile(file)) break;
		}
	}

	function handleRefUpload(e: Event) {
		const input = e.target as HTMLInputElement;
		acceptRefFiles(Array.from(input.files ?? []));
		input.value = '';
	}

	function handleRefPaste(e: ClipboardEvent) {
		if (!caps.edit) return;
		const files = Array.from(e.clipboardData?.items ?? [])
			.filter((i) => i.type.startsWith('image/'))
			.map((i) => i.getAsFile())
			.filter((f): f is File => f !== null);
		if (files.length === 0) return;
		e.preventDefault();
		acceptRefFiles(files);
	}

	function handleRefDrop(e: DragEvent) {
		if (!caps.edit) return;
		const files = Array.from(e.dataTransfer?.files ?? []).filter((f) =>
			f.type.startsWith('image/')
		);
		if (files.length === 0) return;
		e.preventDefault();
		acceptRefFiles(files);
	}

	function handleRefDragOver(e: DragEvent) {
		// Only claim the drop when there is somewhere to put it; otherwise let the
		// browser do whatever it would normally do with the file.
		if (caps.edit && refSlotsFree > 0) e.preventDefault();
	}

	function removeRefImage(id: number) {
		refImages = refImages.filter((r) => r.id !== id);
		refImageError = null;
	}

	function handleGenerate() {
		if (!prompt.trim() || generating || evaluationLoading) return;

		if (caps.edit && refImages.length > 0) {
			// /v1/images/edits has no SSE and reads its own field set; the store
			// carries the difference so the form stays one submit path.
			imageStore.generateWithReferences(
				{
					prompt: prompt.trim(),
					negative_prompt: negativePrompt.trim() || undefined,
					size,
					steps,
					cfg_scale: cfgScale,
					seed: seed >= 0 ? seed : undefined,
					response_format: 'b64_json',
					lora: loraField()
				},
				refImages.map((r) => r.b64)
			);
			return;
		}

		imageStore.generate({
			...(isKrea2 ? { sampler, ...(sampler === 'euler_ancestral' ? { eta } : {}) } : {}),
			prompt: prompt.trim(),
			negative_prompt: negativePrompt.trim() || undefined,
			size,
			steps,
			cfg_scale: cfgScale,
			seed: seed >= 0 ? seed : undefined,
			// ALWAYS TRUE. This is the progress channel, not the preview switch.
			stream: true,
			// 0 means "progress events, no preview images", honoured server-side.
			preview_interval: previewOn ? 2 : 0,
			response_format: 'b64_json',
			denoise_tile_size: denoiseTileSize > 0 ? denoiseTileSize : undefined,
			lora: loraField()
		});
	}

	function handleCancel() {
		imageStore.cancelGeneration();
	}

	function handleKeydown(e: KeyboardEvent) {
		if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
			e.preventDefault();
			handleGenerate();
		}
	}
</script>

<svelte:window onpaste={handleRefPaste} ondragover={handleRefDragOver} ondrop={handleRefDrop} />

<div class="rounded-xl border bg-card p-3 shadow-sm sm:p-4">
	<!--
		P2-4: `flex gap-3` put a 120 px Generate button beside the textarea at every
		width. At 390 px, inside a column the sidebar had already reduced to ~40 px,
		the prompt collapsed to nothing. Stacked below `sm`, side by side above.
	-->
	{#if caps.edit && refImages.length > 0}
		<div
			class="mb-2 flex items-center gap-2 rounded-md border bg-muted/40 px-2 py-1.5"
			role="group"
			aria-label="Reference images"
			data-testid="img-reference-slots"
		>
			{#each refImages as ref, i (ref.id)}
				<div class="relative shrink-0">
					<img
						src="data:{ref.mime};base64,{ref.b64}"
						alt="Reference {i + 1}: {ref.name}"
						title={ref.name}
						class="h-10 w-10 rounded object-cover"
					/>
					<button
						type="button"
						class="absolute -top-1.5 -right-1.5 rounded-full bg-background p-0.5 shadow ring-1 ring-border hover:bg-accent"
						aria-label="Remove reference image {i + 1}: {ref.name}"
						title="Remove {ref.name}"
						onclick={() => removeRefImage(ref.id)}
					>
						<X class="h-3 w-3" />
					</button>
				</div>
			{/each}
			<p class="min-w-0 flex-1 text-xs text-muted-foreground">
				{refImages.length} of {caps.max_reference_images} reference{caps.max_reference_images === 1
					? ''
					: 's'} — generation will be conditioned on {refImages.length === 1 ? 'it' : 'them'}
			</p>
		</div>
	{/if}
	{#if refImageError}
		<p class="mb-2 text-xs text-destructive" role="alert">{refImageError}</p>
	{/if}
	<div class="flex flex-col gap-3 sm:flex-row">
		<div class="min-w-0 flex-1">
			{#if prefillNote}
				<p
					data-testid="image-prefill-note"
					role="status"
					class="mb-2 rounded-md bg-muted px-2 py-1 text-xs text-muted-foreground"
				>
					{prefillNote}
				</p>
			{/if}
			<!-- AC 6: a visually-hidden label, because the placeholder is not a name. -->
			<Label class="sr-only" for="img-prompt">Prompt</Label>
			<Textarea
				id="img-prompt"
				aria-label="Prompt"
				placeholder="Describe the image you want to generate..."
				bind:value={prompt}
				onkeydown={handleKeydown}
				rows={2}
				class="resize-none border-0 bg-transparent px-0 text-base shadow-none focus-visible:ring-0"
			/>
		</div>
		<div class="flex shrink-0 flex-col gap-2 max-sm:w-full">
			{#if generating}
				<!--
					P3-3. This was `variant="destructive"` at `size="lg"` — a solid red
					block, and for the three to fifteen minutes a render takes it was
					the single most visually dominant element on the page. The user is
					waiting for something they asked for; the loudest thing on screen
					should not be the button that throws it away.

					Still full width, still the same size and position, still one
					click: nothing about reaching it changed, and destructive intent
					is still legible from the outline and the hover. Only the shouting
					is gone.
				-->
				<Button
					variant="outline"
					size="lg"
					onclick={handleCancel}
					data-testid="cancel-generation"
					class="h-11 w-full border-destructive/40 text-destructive hover:bg-destructive/10 hover:text-destructive sm:h-full sm:w-auto sm:min-w-[120px]"
				>
					<Square class="mr-2 h-4 w-4" />
					Cancel
				</Button>
			{:else}
				<Button
					size="lg"
					onclick={handleGenerate}
					disabled={!prompt.trim() || evaluationLoading}
					class="h-11 w-full sm:h-full sm:w-auto sm:min-w-[120px]"
				>
					<ImagePlus class="mr-2 h-4 w-4" />
					{refImages.length > 0 ? 'Generate from ref' : 'Generate'}
				</Button>
				<!--
					NO REFERENCE CONTROL AT ALL when the loaded model reports
					`edit: false`. Not disabled, not explained-away: absent. A
					text-to-image-only model has nothing to do with a reference image,
					and a greyed button is still an invitation to wonder what it wants.
				-->
				{#if caps.edit}
					<Button
						variant="outline"
						size="sm"
						class="w-full sm:w-auto"
						data-testid="img-reference-button"
						disabled={refSlotsFree === 0}
						title={refSlotsFree === 0
							? `All ${caps.max_reference_images} reference slots are full — remove one to attach another`
							: 'Attach a reference image (or paste/drop one anywhere on this page)'}
						onclick={() => refFileInput?.click()}
					>
						<Upload class="mr-1 h-3.5 w-3.5" />
						Reference ({refImages.length}/{caps.max_reference_images})
					</Button>
					<input
						type="file"
						accept="image/png,image/jpeg,image/webp,image/bmp"
						multiple={caps.max_reference_images > 1}
						class="hidden"
						bind:this={refFileInput}
						onchange={handleRefUpload}
					/>
				{/if}
			{/if}
		</div>
	</div>

	<!-- Compact settings row -->
	<div class="mt-3 flex flex-wrap items-center gap-3 border-t pt-3">
		<div class="flex items-center gap-2">
			<Label class="shrink-0 text-xs text-muted-foreground" for="img-size">Size</Label>
			<Select.Root type="single" bind:value={size} onValueChange={() => (sizeExplicit = true)}>
				<Select.Trigger id="img-size" aria-label="Image size" class="h-8 w-[160px] text-xs">
					{sizes.find((s) => s.value === size)?.label ?? size}
				</Select.Trigger>
				<Select.Content>
					{#each sizes as s}
						<Select.Item value={s.value}>{s.label}</Select.Item>
					{/each}
				</Select.Content>
			</Select.Root>
		</div>

		<div class="flex items-center gap-2">
			<Label class="shrink-0 text-xs text-muted-foreground" for="img-steps">Steps</Label>
			<Input
				id="img-steps"
				aria-label="Denoising steps"
				data-testid="img-steps"
				type="number"
				min={limits.steps.min}
				max={limits.steps.max}
				bind:value={steps}
				oninput={() => (stepsExplicit = true)}
				onblur={() => (steps = clampField('Steps', steps, limits.steps, 20))}
				class="h-8 w-[70px] text-xs"
			/>
		</div>

		<div class="flex items-center gap-2">
			<Label class="shrink-0 text-xs text-muted-foreground" for="img-cfg">CFG</Label>
			<Input
				id="img-cfg"
				aria-label="Classifier-free guidance scale"
				data-testid="img-cfg"
				type="number"
				min={limits.cfgScale.min}
				max={limits.cfgScale.max}
				step={0.5}
				bind:value={cfgScale}
				oninput={() => (cfgExplicit = true)}
				title="0 uses the model default"
				onblur={() => (cfgScale = clampField('CFG', cfgScale, limits.cfgScale, 7))}
				class="h-8 w-[70px] text-xs"
			/>
			<details class="relative text-xs">
				<summary class="cursor-pointer text-muted-foreground" aria-label="What does CFG mean?">CFG help</summary>
				<div class="absolute right-0 z-30 mt-2 w-80 space-y-2 rounded-lg border bg-background p-4 shadow-lg">
					<p><strong>CFG means classifier-free guidance.</strong> For standard diffusion models, it amplifies the difference between your prompt and the negative prompt.</p>
					<p>Higher values push harder toward the prompt, but can add harsh edges, oversaturation, or artifacts. Lower values apply less amplification. It is not a quality percentage.</p>
					{#if /turbo|lightning|klein|schnell/i.test(diffusionModelsStore.loadedImageModel?.id ?? '')}
						<p>This is a distilled model. Start with its supplied default; SDXL-style high CFG values may harm its output.</p>
					{:else if /sdxl/i.test(diffusionModelsStore.loadedImageModel?.architecture ?? '')}
						<p>For SDXL, including WAI Illustrious, try 4–7 as a starting range. Compare the same prompt and seed, changing CFG by 0.5–1 at a time.</p>
					{:else}
						<p>Guidance behavior varies by model. Some models use learned guidance or were distilled for a low value; start with the model default.</p>
					{/if}
					<p>In Newt, 0 selects the model default{diffusionModelsStore.loadedImageModel?.generation_defaults?.cfg_scale !== undefined ? ` (${diffusionModelsStore.loadedImageModel.generation_defaults.cfg_scale})` : ''}. For standard CFG, 1 uses the prompt prediction without extra amplification.</p>
				</div>
			</details>
		</div>

		<!--
			── P2-9: THE PREVIEW CHECKBOX NO LONGER PROMISES WHAT THE HOST CANNOT
			   PAY ────────────────────────────────────────────────────────────
			The two reviews disagreed about whether this control does anything.
			Reproduced on this branch: previews are decoded by TAESD, a ~10 MB
			tiny VAE the server auto-discovers in its models directory. With one
			present every SSE progress event carries a `preview`; without one the
			callback is never installed and the stream carries 7 progress events
			and 0 previews -- measured with curl on this branch. The audit's host
			had a TAESD file, the design review's did not.
			The plan said "fix or remove, do not ship a promise that pays only
			sometimes". Neither was right: the control now REFLECTS THE HOST. It
			is disabled, unchecked and explained where previews are impossible,
			and untouched where they work.
		-->
		<div class="flex items-center gap-1.5">
			<Checkbox
				id="img-stream"
				bind:checked={livePreview}
				disabled={previewUnavailable}
				data-testid="img-preview-toggle"
			/>
			<Label
				for="img-stream"
				class="cursor-pointer text-xs {previewUnavailable
					? 'text-muted-foreground/60'
					: 'text-muted-foreground'}"
			>
				Preview
			</Label>
			{#if previewUnavailable}
				<span class="text-[10px] text-muted-foreground/80" data-testid="img-preview-unavailable">
					— no preview decoder (TAESD) on this server
				</span>
			{/if}
		</div>

		<!--
			NO LoRA CONTROL AT ALL unless the server says this model merges one
			AND has at least one compatible adapter indexed. Absent, not disabled:
			a greyed dropdown over an empty list is an invitation to wonder what
			is missing, and the honest answer ("this model cannot take one" /
			"none are installed") is not something a disabled control conveys.
		-->
		{#if loraAvailable}
			<div
				class="flex max-w-full min-w-0 flex-wrap items-center gap-2"
				data-testid="img-lora-controls"
			>
				<Label class="shrink-0 text-xs text-muted-foreground" for="img-lora">LoRA</Label>
				<Select.Root type="single" bind:value={selectedLora}>
					<Select.Trigger
						id="img-lora"
						aria-label="LoRA adapter"
						class="h-8 w-[180px] min-w-0 shrink-0 text-xs"
						title={selectedLoraLabel}
					>
						<span class="min-w-0 flex-1 truncate text-left">{selectedLoraLabel}</span>
					</Select.Trigger>
					<Select.Content>
						<Select.Item value={LORA_NONE}>None</Select.Item>
						{#each compatibleLoras as l (l.id)}
							<!-- An in-context adapter is the one that brings reference
							     slots with it, so the list says which ones do. -->
							<Select.Item value={l.id} class="max-w-[min(80vw,40rem)] break-all whitespace-normal">
								{l.id}{l.lora_in_context ? ' — reference images' : ''}
							</Select.Item>
						{/each}
					</Select.Content>
				</Select.Root>
				{#if selectedLora !== LORA_NONE}
					<div class="flex shrink-0 items-center gap-2">
						<input
							id="img-lora-scale"
							type="range"
							min={loraMinScale}
							max="2"
							step="0.05"
							aria-label="LoRA scale"
							data-testid="img-lora-scale"
							bind:value={loraScale}
							class="h-8 w-[100px] cursor-pointer accent-primary"
						/>
						<span class="w-[2.2rem] shrink-0 text-xs text-muted-foreground tabular-nums">
							{Number(loraScale).toFixed(2)}
						</span>
					</div>
				{/if}
			</div>
			<!-- The server's own sentence about the SELECTED adapter, shown where
			     the adapter is chosen. Rendered verbatim rather than restated, so
			     the picker and the API say the same thing. -->
			{#if selectedLoraRow?.lora_guidance}
				<p
					class="max-w-full text-xs break-words text-muted-foreground"
					data-testid="img-lora-guidance"
				>
					{selectedLoraRow.lora_guidance}
				</p>
			{/if}
		{/if}

		<button
			class="ml-auto flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
			aria-expanded={showAdvanced}
			aria-label={showAdvanced ? 'Hide advanced settings' : 'Show advanced settings'}
			onclick={() => (showAdvanced = !showAdvanced)}
		>
			{showAdvanced ? 'Less' : 'More'}
			{#if showAdvanced}
				<ChevronUp class="h-3 w-3" />
			{:else}
				<ChevronDown class="h-3 w-3" />
			{/if}
		</button>
	</div>

	<!--
		P2-5: what was clamped and to what. A value that silently changes under the
		user is its own defect, so the clamp announces itself. `role="status"` so a
		screen reader hears it without the focus being stolen from the next field.
	-->
	{#if clampNote}
		<p
			class="mt-2 text-xs text-amber-600 dark:text-amber-500"
			role="status"
			data-testid="img-clamp-note"
		>
			{clampNote}
		</p>
	{/if}

	<!-- Advanced settings (collapsed by default) -->
	{#if showAdvanced}
		<div class="mt-3 flex flex-wrap items-end gap-4 border-t pt-3">
			{#if isKrea2 && refImages.length === 0}
				<div class="space-y-1">
					<Label for="img-sampler">Sampler</Label>
					<select
						id="img-sampler"
						aria-label="Sampler"
						bind:value={sampler}
						class="h-8 rounded border bg-background text-xs"
					>
						<option value="euler">Euler</option>
						<option value="euler_ancestral">Euler Ancestral (experimental)</option>
					</select>
				</div>
				{#if sampler === 'euler_ancestral'}
					<div class="space-y-1">
						<Label for="img-eta">Ancestral noise (eta)</Label>
						<Input
							id="img-eta"
							type="number"
							min={0}
							max={1}
							step={0.1}
							bind:value={eta}
							onblur={() => (eta = clampField('Ancestral noise', eta, { min: 0, max: 1 }, 1))}
							class="h-8 w-[120px] text-xs"
						/>
					</div>
				{/if}
			{/if}
			<div class="space-y-1">
				<Label class="text-xs text-muted-foreground" for="img-negative">Negative Prompt</Label>
				<Input
					id="img-negative"
					aria-label="Negative prompt"
					placeholder="What to avoid..."
					bind:value={negativePrompt}
					class="h-8 w-full text-xs sm:w-[280px]"
				/>
			</div>
			<div class="space-y-1">
				<Label class="text-xs text-muted-foreground" for="img-seed">Seed (-1 = random)</Label>
				<Input
					id="img-seed"
					aria-label="Seed, -1 for random"
					data-testid="img-seed"
					type="number"
					min={-1}
					bind:value={seed}
					onblur={() =>
						(seed = clampField('Seed', seed, { min: -1, max: Number.MAX_SAFE_INTEGER }, -1))}
					class="h-8 w-[120px] text-xs"
				/>
			</div>
			<div class="space-y-1">
				<Label class="text-xs text-muted-foreground" for="img-tiling">Denoise Tiling</Label>
				<Select.Root
					type="single"
					value={String(denoiseTileSize)}
					onValueChange={(v) => (denoiseTileSize = Number(v))}
				>
					<Select.Trigger id="img-tiling" aria-label="Denoise tiling" class="h-8 w-[130px] text-xs">
						{denoiseTileSize === 0 ? 'Off' : `${denoiseTileSize}px`}
					</Select.Trigger>
					<Select.Content>
						<Select.Item value="0">Off</Select.Item>
						<Select.Item value="256">256px</Select.Item>
						<Select.Item value="512">512px</Select.Item>
						<Select.Item value="768">768px</Select.Item>
						<Select.Item value="1024">1024px</Select.Item>
					</Select.Content>
				</Select.Root>
			</div>
		</div>
	{/if}
</div>
