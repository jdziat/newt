<script lang="ts">
	import { Film, Square, Upload, X, ChevronDown, ChevronUp, Minus, Plus } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import Label from '$lib/components/ui/label/label.svelte';
	import Textarea from '$lib/components/ui/textarea/textarea.svelte';
	import { videoStore, isVideoGenerating } from '$lib/stores/video-generation.svelte';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import {
		deriveFrameCount,
		frameAdjustmentNotice,
		frameHintCeiling,
		frameUnavailableNotice,
		nextFrameCount,
		prevFrameCount,
		snapFrameCount
	} from '$lib/utils/video-frames';
	import { generationLimits, clampToBound } from '$lib/stores/generation-limits.svelte';
	import { generationPrefill } from '$lib/stores/generation-prefill.svelte';
	import { onMount, untrack } from 'svelte';
	import { videoDraftStore } from '$lib/stores/video-draft.svelte';
	import { emptyVideoDraft, videoDraftAsset, type VideoDraft } from '$lib/services/video-draft';
	let draftReady = $state(false);
	let expectedModelId = $state<string | null>(null);
	let expectedModelName = $state<string | null>(null);
	let readEpoch = 0;

	// ── INPUT CLAMPS, AGAINST THE SERVER'S OWN BOUNDS (P2-5) ─────────────────
	//
	// `frames` was already snapped to the server's enumerated set (Phase 1). The
	// three that were not are here: fps, steps and cfg_scale went out unchecked,
	// and until this phase the SERVER did not bound them either. Read from
	// /v1/videos/status, so the form clamps to what this build enforces.
	let limits = $derived(generationLimits.video);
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

	let prompt = $state('');
	let negativePrompt = $state('');
	// Deliberately null, not 16. There is no frame count that is correct for
	// every video architecture -- 16 is AnimateDiff's default and is REFUSED by
	// LTX-2.5, which needs 1 plus a multiple of 8. The real value is derived from
	// the server's per-model constraint below, and stays null (control disabled)
	// until it arrives.
	let frames = $state<number | null>(null);
	// What the user typed, before snapping. Committed on blur/Enter.
	let framesDraft = $state('');
	// Set whenever the UI changed a value the user asked for, so it can say so.
	let framesNotice = $state<string | null>(null);
	let fps = $state(8);
	let steps = $state(25);
	let cfgScale = $state(7.0);
	let seed = $state(-1);
	let sourceImage = $state<string | null>(null);
	let sourceImageName = $state('');
	// THE FILE'S REAL MIME TYPE, carried through to the preview's data: URI.
	//
	// Review F12: the preview hardcoded `data:image/png`, so a JPEG or WebP was
	// mislabelled (browsers sniff, so it rendered anyway) and an SVG -- which the
	// old `image/` whitelist admitted -- produced a silently broken thumbnail
	// with no message at all.
	let sourceImageMime = $state('image/png');
	let sourceImageError = $state<string | null>(null);
	let showAdvanced = $state(false);
	let generating = $derived(isVideoGenerating());
	let fileInput = $state<HTMLInputElement | null>(null);

	// ── Frame count ──────────────────────────────────────────────────────────
	//
	// The set of counts the loaded model accepts comes from the server
	// (GET /v1/videos/status -> frames.valid), enumerated by the same validator
	// that returns the 400. Nothing here restates any model's rule.

	// ── TWEAK AND REGENERATE (P2-11) ─────────────────────────────────────────
	//
	// See the image form for the shape. One video-specific rule: the FRAME COUNT
	// IS NOT PREFILLED. Frames is the number that governs whether the request
	// fits the graph pool, its legal set is per-model and arrives asynchronously
	// from /v1/videos/status, and a count from a different model is exactly the
	// un-enumerated number P0-2 removed from this form. `frames` therefore stays
	// null and re-derives from the loaded model's constraint; the note says the
	// original count so the user can retype it if the model accepts it.
	let prefillNote = $state<string | null>(null);

	onMount(() => {
		let mounted = true;
		void (async () => {
			await videoDraftStore.load();
			if (!mounted) return;
			applyDraft(videoDraftStore.draft);
			draftReady = true;
			void generationLimits.refresh();

			const prefill = generationPrefill.take('video');
			if (!prefill) return;
			applyDraft(emptyVideoDraft());
			if (prefill.imageConditioned) sourceImageName = 'source image from previous generation';

			prompt = prefill.prompt;
			negativePrompt = prefill.negativePrompt;
			if (prefill.steps > 0) steps = prefill.steps;
			if (prefill.cfgScale > 0) cfgScale = prefill.cfgScale;
			if (prefill.fps && prefill.fps > 0) fps = prefill.fps;
			seed = prefill.seedKnown ? prefill.seed : -1;
			// OPEN THE ADVANCED SECTION. The seed lives behind that disclosure, so a
			// reused seed that lands there while it is collapsed is a value the user
			// was told about and cannot see or change -- which is the opposite of
			// "ready to modify".
			showAdvanced = true;

			const seedPart = prefill.seedKnown
				? `Settings and seed ${prefill.seed} loaded from an earlier generation.`
				: 'Settings loaded from an earlier generation. That render used a random seed, so it cannot be reproduced exactly.';
			const framePart = prefill.frames
				? ` Frame count is not carried over — that render used ${prefill.frames} frames, and the legal set depends on the loaded model.`
				: '';
			// Review finding 9 (LOW-MED). `image_conditioned` is persisted; the image
			// itself is not. Reusing the seed of an img2vid render without the same
			// conditioning image produces a completely different clip, and the data
			// needed to warn was already in the record. Same shape as the frames
			// refusal — refuse, and SAY the thing that was refused.
			const condPart = prefill.imageConditioned
				? ' That render was conditioned on an uploaded image. The image itself is not stored, so re-attach it before generating or the clip will be completely different.'
				: '';
			prefillNote = seedPart + framePart + condPart;
		})();
		return () => {
			mounted = false;
		};
	});

	let constraint = $derived(videoStore.frameConstraint);
	let validFrames = $derived(constraint?.valid ?? []);
	let framesKnown = $derived(validFrames.length > 0);
	// Read from `valid`, never from `valid_up_to` -- the two contradicted each
	// other on a pre-fix server (Phase 1 review F2) and this is the one produced
	// by asking the validator.
	let framesCeiling = $derived(frameHintCeiling(constraint));
	// Finding 20. A loaded model that currently accepts NO frame count is a real,
	// reachable state since Phase 3 started trimming the list against live device
	// memory. It used to render as a blank, disabled stepper and no words at all.
	let framesUnavailable = $derived(frameUnavailableNotice(constraint));

	// ── Size (P1-4) ──────────────────────────────────────────────────────────
	//
	// THE PICKER IS GONE FOR TEXT-TO-VIDEO, BECAUSE THE SERVER IGNORES IT.
	//
	// `size` is parsed, validated, and then DISCARDED for a text-only request:
	// the model renders at a resolution fixed when it was loaded. A dropdown that
	// changes nothing is worse than no dropdown -- it is the reason a result card
	// could confidently print "512x512" over a clip that was 832x480, because the
	// request was the only size the UI had ever been told about.
	//
	// With an image attached the size IS load-bearing: the conditioning frame is
	// resized to it, and the server refuses a mismatch rather than silently
	// reframing the picture. There is exactly one size that can be sent in that
	// case -- the model's own -- so the control is a read-out there too.
	//
	// Either way the honest control is the same: show what the server says it
	// renders at, and say so.
	let nativeSize = $derived(videoStore.nativeSize);

	// ── Size picker (text-to-video, LTX only) ─────────────────────────────
	//
	// The server now honours `size` for a text-only LTX-2.5 render via a
	// per-request override, so the honest control is a real one again -- for
	// those requests, and only those. Presets are multiples of 32 (the LTX-2.5
	// VAE spatial compression); the server still validates against the loaded
	// VAE and a pending continuation, so the picker is advisory-fast, not
	// load-bearing-truthful: the result card reports what actually rendered.
	// With an image attached the size stays pinned to the model's own (the
	// server refuses a mismatch rather than reframing the picture), and a
	// continuation must use the carried tail's size, so both cases read back
	// the native value instead.
	const RENDER_SIZE_PRESETS = [
		'768x512',
		'512x512',
		'1024x576',
		'1280x720',
		'1024x1024',
		'1536x864'
	] as const;
	let renderSize = $state<string | null>(null);
	let renderSizeKnown = $derived(nativeSize !== null);
	// LTX gate: only LTX-2.5 honours the per-request override; other video
	// architectures read the model defaults and cannot take a size.
	let ltxLoaded = $derived((constraint?.model_type ?? '').toLowerCase().includes('ltx'));
	// A pending continuation is pinned to the carried tail's geometry (the
	// server refuses a mismatch by name), so the picker hides for those.
	// A carried render tail does NOT hide the picker: the form never sends
	// `continue` on its own, so a plain Generate is a fresh clip that may use
	// any valid size. Only an attached image keeps the size pinned.
	let renderSizePicker = $derived(ltxLoaded && !sourceImage);
	let effectiveSize = $derived(
		sourceImage || !renderSizePicker || !renderSize ? nativeSize : renderSize
	);
	// A user-picked size that differs from the model default goes out on the
	// request; the server stages the override and clears it after the render.
	let sizeToSendOverride = $derived(
		sourceImage ? nativeSize : renderSizePicker && renderSize && renderSize !== nativeSize ? renderSize : undefined
	);

	// ── Why Generate cannot succeed, in the user's words ─────────────────────
	//
	// A disabled button with no explanation and an enabled button that does
	// nothing are the same defect wearing different clothes; this is the reason
	// text, and the button's `disabled` is derived FROM it so the two cannot
	// disagree. Null means the form can be submitted.
	//
	// EVERY BRANCH NAMES SOMETHING THE USER CAN DO. "LTX-2.5 accepts 361 frame
	// counts up to 2881" told a user who had typed 100 nothing they could act on;
	// each message below either names an accepted value or names the control to
	// use.
	let blockingReason = $derived.by((): string | null => {
		if (!draftReady) return 'Restoring your video draft…';
		if (missingAssets.length)
			return 'Reattach the missing draft images or remove those dependencies before generating.';
		if (
			expectedModelId &&
			diffusionModelsStore.loadedVideoModel &&
			expectedModelId !== diffusionModelsStore.loadedVideoModel.id
		)
			return 'This draft uses a different video model. Load its model or explicitly use the currently loaded model below.';
		if ((endImage || midImage) && !ltxLoaded)
			return 'The loaded model does not support middle/end keyframes. Use an LTX model or remove those keyframes.';

		// P1-8. Clicking Generate with no model selected used to silently start a
		// job, because the server helpfully auto-selects the only installed video
		// model -- correct for an API caller, wrong as an invisible trigger for a
		// 15.7 GB load nobody chose.
		if (!diffusionModelsStore.loadedVideoModel) {
			return 'Select a video model in the sidebar first — generating would otherwise load one you did not choose.';
		}
		if (diffusionModelsStore.modelLoading) {
			return 'A model is still loading. Generate becomes available when it is resident.';
		}
		// P1-2. The prompt is mandatory on /v1/videos/generations, INCLUDING with
		// an image attached: the working img2vid path is that endpoint plus an
		// `image` field, not the promptless /v1/videos/from-image. The old form
		// disabled the prompt box whenever an image was attached, which made the
		// only supported request unreachable from the UI.
		if (!prompt.trim()) {
			return sourceImage
				? 'Describe the motion you want. Image-to-video still needs a prompt — it guides what happens to the picture.'
				: 'Enter a prompt describing the video you want.';
		}
		if (sourceImageError) {
			return sourceImageError;
		}
		if (kfError) return kfError;
		// Finding 20. Before this, a constraint with an empty `valid` list left
		// `frames` null, skipped the count check below (`framesKnown` is false),
		// and let Generate through -- so the one case where we KNOW nothing can
		// be rendered was the one case that submitted without complaint. The
		// server's 400 was doing the explaining.
		//
		// The full explanation is rendered next to the frame control itself,
		// where the blank stepper is; this says only that it blocks, so the
		// same paragraph is not printed twice on one screen.
		if (framesUnavailable) {
			return 'No clip length is available right now — see the note under Frames.';
		}
		if (frames !== null && framesKnown && !validFrames.includes(frames)) {
			const suggestion = snapFrameCount(frames, validFrames);
			const model = constraint?.model_type ?? 'This model';
			return `${model} cannot produce ${frames} frames. Try ${suggestion}.`;
		}
		if (steps < 1 || steps > 150) {
			return 'Steps must be between 1 and 150.';
		}
		if (fps < 1 || fps > 60) {
			return 'FPS must be between 1 and 60.';
		}
		return null;
	});

	$effect(() => {
		// Re-derive whenever the loaded video model changes. Reading the id here
		// is what subscribes this effect to a model switch; the value valid for
		// the old model may be an error for the new one.
		void diffusionModelsStore.loadedVideoModel?.id;
		void videoStore.fetchFrameConstraint();
	});

	$effect(() => {
		const c = constraint;
		if (!draftReady || !c) return;

		// AN UNENUMERATED CONSTRAINT LEAVES THE COUNT NULL, NOT 1.
		//
		// `deriveFrameCount`'s documented fallback for an empty `valid` list is
		// `current ?? recommended ?? min`, which lands on min = 1. Applied here
		// that manufactured a frame count out of the server saying nothing -- and
		// then, because 1 is valid for every architecture, the freshly loaded
		// model's own recommendation could never displace it. That is how the
		// audit's "frames = 1, every control disabled" state SURVIVED a model
		// load: the 1 looked like a value the user had chosen.
		//
		// Null is the honest state. The control shows empty and disabled, and
		// handleGenerate omits `frames` so the server applies its own default.
		if (c.valid.length === 0) {
			frames = null;
			framesDraft = '';
			return;
		}

		const derived = deriveFrameCount(frames, c);
		if (derived !== frames) {
			// Only announce when a value the user had chosen was moved. Filling in
			// the model's default from null is not a change to what was asked for.
			if (frames !== null) {
				framesNotice = frameAdjustmentNotice(frames, derived, c.model_type);
			}
			frames = derived;
		}
		framesDraft = String(derived);
	});

	function commitFramesDraft() {
		const parsed = Number.parseInt(framesDraft, 10);
		if (!Number.isFinite(parsed)) {
			framesDraft = String(frames ?? '');
			return;
		}
		const snapped = snapFrameCount(parsed, validFrames);
		framesNotice = frameAdjustmentNotice(parsed, snapped, constraint?.model_type ?? null);
		frames = snapped;
		framesDraft = String(snapped);
	}

	function stepFrames(direction: 1 | -1) {
		if (frames === null) return;
		const next =
			direction === 1 ? nextFrameCount(frames, validFrames) : prevFrameCount(frames, validFrames);
		frames = next;
		framesDraft = String(next);
		framesNotice = null;
	}

	function handleFramesKeydown(e: KeyboardEvent) {
		if (e.key === 'Enter') {
			e.preventDefault();
			commitFramesDraft();
		}
	}

function handleGenerate() {
if (generating) return;
if (blockingReason !== null) return;

		// A NULL FRAME COUNT IS SUBMITTED AS ABSENT, NOT AS A GUESS.
		//
		// This used to `return` silently when the count was unknown, so on a
		// server that did not enumerate a constraint -- which was EVERY server,
		// because the video context was never loaded -- clicking Generate did
		// nothing at all, with no message. The alternative it replaced was worse:
		// posting a client-side constant, which is how `frames: 16` reached the
		// server and core-dumped it.
		//
		// Omitting the field is the honest third option. The server then applies
		// its own per-model recommendation, which is by construction a count that
		// model can decode -- something no constant here can promise.
		let framesToSend: number | null = frames;
		if (framesToSend !== null && framesKnown) {
			const snapped = snapFrameCount(framesToSend, validFrames);
			if (snapped !== framesToSend) {
				framesNotice = frameAdjustmentNotice(framesToSend, snapped, constraint?.model_type ?? null);
				frames = snapped;
				framesDraft = String(snapped);
			}
			framesToSend = snapped;
		}

		// ONE CALL, ONE ENDPOINT, IMAGE OR NOT (P1-1).
		//
		// The image is just another field on /v1/videos/generations. The branch
		// that used to route an attached image to /v1/videos/from-image is gone:
		// that path takes no prompt, whitelists the model to svd|svd-xt, and drops
		// an LTX-2.5 render's audio track.
		videoStore.generate({
			prompt: prompt.trim(),
			negative_prompt: negativePrompt.trim() || undefined,
			// Sent only when it is load-bearing; see the note on `sizeToSend`.
			// Read the DERIVED directly: aliasing a $derived into a plain let
			// snapshots it once at initialisation, and the request would go out
			// with a stale (undefined) size.
			...(sizeToSendOverride ? { size: sizeToSendOverride } : {}),
			// KEYFRAMES OR IMAGE, NEVER BOTH -- the server refuses the combination
			// by name, so the form makes the choice explicit: any end/middle frame
			// promotes the whole set (start image included) to `keyframes`.
			...(endImage || midImage
				? {
						keyframes: [
							...(sourceImage ? [{ image: sourceImage, frame: 0 }] : []),
							...(midImage
								? [{ image: midImage, frame: Math.floor((framesToSend ?? 33) / 2) }]
								: []),
							...(endImage ? [{ image: endImage, frame: 'last' as const }] : [])
						]
					}
				: sourceImage
					? { image: sourceImage }
					: {}),
			// SUBJECTS ride along beside either conditioning shape: they answer a
			// different question and the server combines them freely.
			...(references.filter((r) => r.data).length
				? {
						references: references.map((r) => r.data).filter((d): d is string => !!d)
					}
				: {}),
			frames: framesToSend,
			fps,
			steps,
			cfg_scale: cfgScale,
			seed: seed >= 0 ? seed : undefined,
			response_format: 'b64_json'
		});
	}

	function handleCancel() {
		videoStore.cancelGeneration();
	}

	function handleKeydown(e: KeyboardEvent) {
		if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
			e.preventDefault();
			handleGenerate();
		}
	}

	// ── Attaching an image ───────────────────────────────────────────────────
	//
	// Upload, drop or PASTE. Paste is the one that matters most in practice: the
	// common img2vid source is a frame someone just copied, and requiring it to
	// be saved to disk first is friction with no purpose.
	//
	// The data URL prefix is kept OFF the stored value and the raw base64 is what
	// goes on the wire; the server strips a `base64,` marker either way, but
	// sending the bare payload is what its schema documents.
	const MAX_IMAGE_BYTES = 12 * 1024 * 1024;

	// The raster formats the server's decoder actually handles. An allow-list
	// rather than a `startsWith('image/')` prefix test, because that prefix
	// admitted `image/svg+xml` -- which is a document, not a raster, and which
	// `llama_image_load_from_memory_channels` cannot decode. Admitting it
	// bought the user a broken preview here and a 400 from the server later
	// (review F12); refusing it up front says why, once, before the upload.
	const ACCEPTED_IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/bmp'];

	function acceptFile(file: File) {
		if (!draftReady) return;
		const epoch = readEpoch;
		sourceImageError = null;

		if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
			sourceImageError = file.type
				? `${file.type} cannot be used as a conditioning frame. Attach a PNG, JPEG, WebP or BMP` +
					(file.type === 'image/svg+xml'
						? ' — an SVG is a drawing description, not pixels, and the server has no renderer for it.'
						: '.')
				: 'That file has no recognisable type. Attach a PNG, JPEG, WebP or BMP.';
			return;
		}
		// Refused HERE, before a multi-megabyte base64 expansion is built in
		// memory and posted. The server caps the DECODED dimensions at 2048 a
		// side; this cap is about not shipping something absurd over the wire.
		if (file.size > MAX_IMAGE_BYTES) {
			sourceImageError = `That image is ${(file.size / 1024 / 1024).toFixed(1)} MB; the limit is ${MAX_IMAGE_BYTES / 1024 / 1024} MB. It is resized to the render size anyway, so a larger source buys nothing.`;
			return;
		}

		sourceImage = null;
		sourceImageName = file.name || 'pasted image';
		sourceImageMime = file.type;
		const reader = new FileReader();
		reader.onload = () => {
			if (epoch !== readEpoch) return;
			const result = reader.result as string;
			sourceImage = result.includes('base64,') ? result.split('base64,')[1] : result;
		};
		reader.onerror = () => {
			sourceImageError = 'That image could not be read.';
		};
		reader.readAsDataURL(file);
	}

	// ── End / middle keyframes (LTX-2.5 only) ───────────────────────────────
	// The server generates the clip BETWEEN pinned frames (~8-frame latent
	// granularity, snapped and logged server-side). The form shows these slots
	// only when the loaded model is LTX: the server would refuse them by name
	// for anything else, and a control that exists to be refused is clutter.
	let endImage = $state<string | null>(null);
	let endImageName = $state('');
	let endImageMime = $state('image/png');
	let midImage = $state<string | null>(null);
	let midImageName = $state('');
	let midImageMime = $state('image/png');
	let kfError = $state<string | null>(null);
	let endFileInput = $state<HTMLInputElement | null>(null);
	let midFileInput = $state<HTMLInputElement | null>(null);


	// ── MSR subject references (LTX-2.5 + the MSR adapter only) ─────────────
	// The server answers POST /v1/videos/generations `references` with a named
	// 400 unless the resident model carries the MSR slot embedding, so the
	// slots appear only on `references_supported` from the model status -- the
	// same honest gate as the continue control. Null (an older server) means
	// unknown, and unknown offers nothing rather than risking the 400.
	interface ReferenceSlot {
		id: number;
		data: string | null;
		name: string;
		mime: string;
	}
	const REFERENCE_SLOTS = 5;
	let references = $state<ReferenceSlot[]>([]);
	let refNextId = 0;
	let refError = $state<string | null>(null);
	let refFileInput = $state<HTMLInputElement | null>(null);
	let referencesSupported = $derived(diffusionModelsStore.videoReferencesSupported === true);
	let refSlotsFree = $derived(REFERENCE_SLOTS - references.length);

	function acceptRefFile(file: File) {
		if (!draftReady) return;
		const epoch = readEpoch;
		refError = null;
		if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
			refError = `${file.type || 'that file'} cannot be a subject reference. Attach a PNG, JPEG, WebP or BMP.`;
			return;
		}
		if (file.size > MAX_IMAGE_BYTES) {
			refError = `That image is ${(file.size / 1024 / 1024).toFixed(1)} MB; the limit is ${MAX_IMAGE_BYTES / 1024 / 1024} MB.`;
			return;
		}
		const reader = new FileReader();
		reader.onload = () => {
			if (epoch !== readEpoch) return;
			const result = reader.result as string;
			const data = result.includes('base64,') ? result.split('base64,')[1] : result;
			// Re-checked on ARRIVAL: the read is async, another read may have
			// taken the last slot while this file was decoding.
			if (references.length >= REFERENCE_SLOTS) return;
			references = [
				...references,
				{ id: refNextId++, data, name: file.name || 'pasted image', mime: file.type }
			];
		};
		reader.onerror = () => {
			refError = 'That image could not be read.';
		};
		reader.readAsDataURL(file);
	}

	function handleRefUpload(e: Event) {
		const input = e.target as HTMLInputElement;
		const file = input.files?.[0];
		if (file) acceptRefFile(file);
		input.value = '';
	}

	function removeReference(id: number) {
		references = references.filter((r) => r.id !== id);
		refError = null;
	}

	function acceptKeyframeFile(file: File, slot: 'end' | 'mid') {
		if (!draftReady) return;
		const epoch = readEpoch;
		kfError = null;
		if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
			kfError = `${file.type || 'that file'} cannot be a keyframe. Attach a PNG, JPEG, WebP or BMP.`;
			return;
		}
		if (file.size > MAX_IMAGE_BYTES) {
			kfError = `That image is ${(file.size / 1024 / 1024).toFixed(1)} MB; the limit is ${MAX_IMAGE_BYTES / 1024 / 1024} MB.`;
			return;
		}
		const reader = new FileReader();
		reader.onload = () => {
			if (epoch !== readEpoch) return;
			const result = reader.result as string;
			const b64 = result.includes('base64,') ? result.split('base64,')[1] : result;
			if (slot === 'end') {
				endImage = b64;
				endImageName = file.name || 'pasted image';
				endImageMime = file.type;
			} else {
				midImage = b64;
				midImageName = file.name || 'pasted image';
				midImageMime = file.type;
			}
		};
		reader.onerror = () => {
			kfError = 'That image could not be read.';
		};
		reader.readAsDataURL(file);
	}

	function handleKeyframeUpload(e: Event, slot: 'end' | 'mid') {
		const input = e.target as HTMLInputElement;
		const file = input.files?.[0];
		if (file) acceptKeyframeFile(file, slot);
		input.value = '';
	}

	function handleImageUpload(e: Event) {
		const input = e.target as HTMLInputElement;
		const file = input.files?.[0];
		if (file) acceptFile(file);
		// Reset so re-selecting the same file fires `change` again.
		input.value = '';
	}

	function handlePaste(e: ClipboardEvent) {
		const item = Array.from(e.clipboardData?.items ?? []).find((i) => i.type.startsWith('image/'));
		if (!item) return;
		const file = item.getAsFile();
		if (!file) return;
		e.preventDefault();
		acceptFile(file);
	}

	function handleDrop(e: DragEvent) {
		const file = e.dataTransfer?.files?.[0];
		if (!file) return;
		e.preventDefault();
		acceptFile(file);
	}

	function applyDraft(draft: VideoDraft) {
		prompt = draft.prompt;
		negativePrompt = draft.negativePrompt;
		frames = draft.frames;
		framesDraft = frames === null ? '' : String(frames);
		fps = draft.fps;
		steps = draft.steps;
		cfgScale = draft.cfgScale;
		seed = draft.seed;
		showAdvanced = draft.showAdvanced;
		expectedModelId = draft.modelId;
		expectedModelName = draft.modelName;
		sourceImage = draft.source?.data ?? null;
		sourceImageName = draft.source?.name ?? '';
		sourceImageMime = draft.source?.mime ?? 'image/png';
		midImage = draft.middle?.data ?? null;
		midImageName = draft.middle?.name ?? '';
		midImageMime = draft.middle?.mime ?? 'image/png';
		endImage = draft.end?.data ?? null;
		endImageName = draft.end?.name ?? '';
		endImageMime = draft.end?.mime ?? 'image/png';
	}
	function newVideo() {
		readEpoch += 1;
		applyDraft(emptyVideoDraft());
		prefillNote = null;
		sourceImageError = null;
		kfError = null;
		refError = null;
		framesNotice = null;
		clampNote = null;
		references = [];
	}
	let missingAssets = $derived([
		...(!sourceImage && sourceImageName ? [`Start: ${sourceImageName}`] : []),
		...(!midImage && midImageName ? [`Middle: ${midImageName}`] : []),
		...(!endImage && endImageName ? [`End: ${endImageName}`] : [])
	]);
	function removeMissingAssets() {
		if (!sourceImage) sourceImageName = '';
		if (!midImage) midImageName = '';
		if (!endImage) endImageName = '';
	}
	function useLoadedModel() {
		expectedModelId = diffusionModelsStore.loadedVideoModel?.id ?? null;
		expectedModelName = diffusionModelsStore.loadedVideoModel?.id ?? null;
	}

	// ── Adapter (LoRA) merged into the video model ──────────────────────────
	//
	// Only adapters converted for this architecture are offered: the server
	// refuses any other base_arch with a 400 naming the converter, so listing
	// them here would only teach the user a refusal.
	let videoLoraChoices = $derived(
		diffusionModelsStore.loraModels.filter((m) => m.lora_base_arch === 'ltx2.5')
	);
	// The pick lives in the store (it rides along on every video load, from
	// here or from the model sidebar); these are function bindings onto it.
	let videoLoraPick = $derived(diffusionModelsStore.videoLoraPick?.id ?? '');
	// The server reports a float32 (0.7 comes back 0.699999988079071); the
	// input shows what was picked, rounded, not the float32 residue.
	let videoLoraScale = $derived(
		Number((diffusionModelsStore.videoLoraPick?.scale ?? 1).toFixed(2))
	);
	function setPick(id: string) {
		diffusionModelsStore.setVideoLoraPick(id, videoLoraScale);
	}
	function setScale(scale: number) {
		diffusionModelsStore.setVideoLoraPick(videoLoraPick, scale);
	}
	let videoLoraDirty = $derived.by(() => {
		const merged = diffusionModelsStore.videoLora;
		const pickedPath = videoLoraChoices.find((m) => m.id === videoLoraPick)?.path ?? '';
		if (!merged) return pickedPath !== '';
		// Compare at float32 precision, or the rounded input would always read
		// as a change against the raw scale the server holds.
		const scaleChanged = Math.abs(merged.scale - videoLoraScale) > 1e-4;
		return merged.path !== pickedPath || (pickedPath !== '' && scaleChanged);
	});
	async function applyVideoLora() {
		const model = diffusionModelsStore.loadedVideoModel;
		if (!model) return;
		await diffusionModelsStore.loadVideoModel(model.id, {
			lora: videoLoraPick || null,
			loraScale: videoLoraScale
		});
	}
	$effect(() => {
		if (draftReady && !expectedModelId && diffusionModelsStore.loadedVideoModel) useLoadedModel();
	});
	$effect(() => {
		if (!draftReady) return;
		const data = {
			prompt,
			negativePrompt,
			frames,
			fps,
			steps,
			cfgScale,
			seed,
			showAdvanced,
			modelId: expectedModelId,
			modelName: expectedModelName
		};
		const source = { data: sourceImage, name: sourceImageName, mime: sourceImageMime };
		const middle = { data: midImage, name: midImageName, mime: midImageMime };
		const end = { data: endImage, name: endImageName, mime: endImageMime };
		untrack(() => {
			const previous = videoDraftStore.draft;
			videoDraftStore.update({
				...data,
				source: videoDraftAsset(source.data, source.name, source.mime, previous.source),
				middle: videoDraftAsset(middle.data, middle.name, middle.mime, previous.middle),
				end: videoDraftAsset(end.data, end.name, end.mime, previous.end)
			});
		});
	});

	function clearSourceImage() {
		sourceImage = null;
		sourceImageName = '';
		sourceImageMime = 'image/png';
		sourceImageError = null;
	}
</script>

<svelte:window onpaste={handlePaste} />

<!-- svelte-ignore a11y_no_static_element_interactions -->
<fieldset
	disabled={!draftReady}
	aria-busy={!draftReady}
	class="min-w-0 rounded-xl border bg-card p-4 shadow-sm"
	ondrop={handleDrop}
	ondragover={(e) => e.preventDefault()}
>
	<div class="mb-3 flex items-center justify-between gap-3">
		<p class="text-xs text-muted-foreground">
			{draftReady
				? videoDraftStore.saved
					? 'Draft saved on this device'
					: 'Saving draft…'
				: 'Restoring video draft…'}
		</p>
		<Button variant="outline" size="sm" disabled={generating} onclick={newVideo}>New video</Button>
	</div>
	{#if expectedModelId}<p
			class="mb-3 truncate text-xs text-muted-foreground"
			title={expectedModelId}
		>
			Draft model: {expectedModelName ?? expectedModelId}
		</p>{/if}
	{#if videoDraftStore.warning}<p
			role="status"
			class="mb-3 text-sm text-amber-700 dark:text-amber-300"
		>
			{videoDraftStore.warning}
		</p>{/if}
	{#if missingAssets.length}
		<div role="alert" class="mb-3 rounded-md border border-amber-500/50 p-3 text-sm">
			<p>Draft images are missing: {missingAssets.join('; ')}. Reattach them before generating.</p>
			<Button variant="outline" size="sm" class="mt-2" onclick={removeMissingAssets}
				>Remove missing image dependencies</Button
			>
		</div>
	{/if}
	{#if expectedModelId && diffusionModelsStore.loadedVideoModel && expectedModelId !== diffusionModelsStore.loadedVideoModel.id}
		<div role="alert" class="mb-3 rounded-md border border-amber-500/50 p-3 text-sm">
			<p>
				This draft was prepared for {expectedModelName ?? expectedModelId}. The loaded model is {diffusionModelsStore
					.loadedVideoModel.id}.
			</p>
			<Button variant="outline" size="sm" class="mt-2" onclick={useLoadedModel}
				>Use loaded model for this draft</Button
			>
		</div>
	{/if}
	{#if diffusionModelsStore.loadedVideoModel && videoLoraChoices.length > 0}
		<div class="mb-3 rounded-md border p-3 text-sm" data-testid="video-lora-panel">
			<Label for="vid-lora" class="text-xs font-medium text-muted-foreground">Adapter (LoRA)</Label>
			<p class="text-[10px] leading-snug text-muted-foreground/80">
				Merged into the video model whenever it loads (from here or from the model list); changing
				it here reloads the model.
				{#if diffusionModelsStore.videoLora}
					<!--
						The scale comes back as a float32 (0.7 reads 0.699999988079071),
						so it is rounded for display; the store keeps the raw value.
					-->
					Merged now: {diffusionModelsStore.videoLora.name} at {Number(
						diffusionModelsStore.videoLora.scale.toFixed(2)
					)}.
				{:else}
					None merged.
				{/if}
			</p>
			<div class="mt-2 flex items-center gap-2">
				<select
					id="vid-lora"
					class="h-8 min-w-0 flex-1 rounded-md border bg-background px-2 text-xs"
					bind:value={() => videoLoraPick, setPick}
					disabled={diffusionModelsStore.modelLoading || isVideoGenerating()}
					data-testid="video-lora-select"
				>
					<option value="">None</option>
					{#each videoLoraChoices as m (m.id)}
						<option value={m.id}>{m.id}</option>
					{/each}
				</select>
				<Input
					type="number"
					min="0"
					max="2"
					step="0.1"
					class="h-8 w-20 text-xs"
					bind:value={() => videoLoraScale, (v) => setScale(Number(v))}
					disabled={!videoLoraPick || diffusionModelsStore.modelLoading}
					aria-label="Adapter scale"
					data-testid="video-lora-scale"
				/>
				<Button
					variant="outline"
					size="sm"
					class="h-8"
					onclick={applyVideoLora}
					disabled={!videoLoraDirty || diffusionModelsStore.modelLoading || isVideoGenerating()}
					data-testid="video-lora-apply"
				>
					{diffusionModelsStore.modelLoading ? 'Reloading…' : 'Apply (reloads model)'}
				</Button>
			</div>
			{#if diffusionModelsStore.error}
				<p role="alert" class="mt-2 text-xs text-destructive">{diffusionModelsStore.error}</p>
			{/if}
		</div>
	{/if}
	<!-- Source image preview (P1-1 / P2-12) -->
	{#if sourceImage}
		<div
			class="mb-3 flex items-center gap-3 rounded-lg border bg-muted/30 p-2"
			data-testid="source-image-banner"
		>
			<img
				src="data:{sourceImageMime};base64,{sourceImage}"
				alt="The image this video will be generated from"
				class="h-14 w-14 rounded-lg border object-cover"
				data-testid="source-image-preview"
			/>
			<div class="min-w-0 flex-1">
				<p class="text-xs font-medium">Animating this image</p>
				<p class="truncate text-xs text-muted-foreground">{sourceImageName}</p>
				<!--
					P2-12: what the affordance actually does. "img2vid" alone told a
					user nothing about whether the picture becomes the first frame,
					a style reference, or something else.
				-->
				<p class="text-xs text-muted-foreground">
					It becomes the clip's first frame. Your prompt describes the motion.
					{#if nativeSize}
						Rendered at {nativeSize}.
					{/if}
				</p>
			</div>
			<Button
				variant="ghost"
				size="sm"
				class="h-8 w-8 p-0"
				aria-label="Remove the source image"
				onclick={clearSourceImage}
			>
				<X class="h-4 w-4" />
			</Button>
		</div>
	{/if}

	{#if referencesSupported}
		<div class="mb-3 flex flex-wrap items-center gap-2" data-testid="video-reference-slots">
			<span class="text-xs text-muted-foreground">Subject references:</span>
			{#each references as ref (ref.id)}
				<span class="flex items-center gap-1.5 rounded-md border bg-muted/30 px-1.5 py-1">
					<img
						src="data:{ref.mime};base64,{ref.data}"
						alt="Subject reference {ref.name}"
						class="h-8 w-8 rounded object-cover"
					/>
					<span class="max-w-[90px] truncate text-xs">{ref.name}</span>
					<button
						type="button"
						class="rounded p-0.5 hover:bg-accent"
						aria-label="Remove subject reference {ref.name}"
						onclick={() => removeReference(ref.id)}
					>
						<X class="h-3 w-3" />
					</button>
				</span>
			{/each}
			{#if refSlotsFree > 0}
				<Button
					variant="outline"
					size="sm"
					class="h-7 text-xs"
					onclick={() => refFileInput?.click()}
				>
					<Upload class="mr-1 h-3 w-3" />
					Add subject
				</Button>
			{/if}
			<span class="text-xs text-muted-foreground">
				— {references.length}/{REFERENCE_SLOTS} the clip will show these subjects
			</span>
		</div>
		<input
			type="file"
			accept="image/png,image/jpeg,image/webp,image/bmp"
			class="hidden"
			aria-label="Choose a subject reference"
			bind:this={refFileInput}
			onchange={handleRefUpload}
		/>
		{#if refError}
			<p class="mb-2 text-xs text-destructive" role="alert">{refError}</p>
		{/if}
	{/if}

	{#if ltxLoaded || endImage || midImage || endImageName || midImageName}
		<div class="mb-3 flex flex-wrap items-center gap-2" data-testid="keyframe-slots">
			<span class="text-xs text-muted-foreground">Keyframes:</span>
			{#each [{ slot: 'mid', img: midImage, name: midImageName, mime: midImageMime, label: 'Middle' }, { slot: 'end', img: endImage, name: endImageName, mime: endImageMime, label: 'End' }] as k (k.slot)}
				{#if k.img}
					<span class="flex items-center gap-1.5 rounded-md border bg-muted/30 px-1.5 py-1">
						<img
							src="data:{k.mime};base64,{k.img}"
							alt="{k.label} frame"
							class="h-8 w-8 rounded object-cover"
						/>
						<span class="max-w-[90px] truncate text-xs">{k.label}: {k.name}</span>
						<button
							type="button"
							class="rounded p-0.5 hover:bg-accent"
							aria-label="Remove {k.label.toLowerCase()} frame"
							onclick={() => {
								if (k.slot === 'end') {
									endImage = null;
									endImageName = '';
								} else {
									midImage = null;
									midImageName = '';
								}
							}}
						>
							<X class="h-3 w-3" />
						</button>
					</span>
				{:else}
					<Button
						variant="outline"
						size="sm"
						class="h-7 text-xs"
						onclick={() => (k.slot === 'end' ? endFileInput : midFileInput)?.click()}
					>
						<Upload class="mr-1 h-3 w-3" />
						{k.label} frame
					</Button>
				{/if}
			{/each}
			<span class="text-xs text-muted-foreground">
				— the clip is generated between pinned frames (~8-frame granularity)
			</span>
		</div>
		<input
			type="file"
			accept="image/png,image/jpeg,image/webp,image/bmp"
			class="hidden"
			aria-label="Choose end keyframe"
			bind:this={endFileInput}
			onchange={(e) => handleKeyframeUpload(e, 'end')}
		/>
		<input
			type="file"
			accept="image/png,image/jpeg,image/webp,image/bmp"
			class="hidden"
			aria-label="Choose middle keyframe"
			bind:this={midFileInput}
			onchange={(e) => handleKeyframeUpload(e, 'mid')}
		/>
		{#if kfError}
			<p class="mb-2 text-xs text-destructive" role="alert">{kfError}</p>
		{/if}
	{/if}
	{#if sourceImageError}
		<p data-testid="source-image-error" role="alert" class="mb-3 text-xs text-destructive">
			{sourceImageError}
		</p>
	{/if}

	{#if prefillNote}
		<p
			data-testid="video-prefill-note"
			role="status"
			class="mb-2 rounded-md bg-muted px-2 py-1 text-xs text-muted-foreground"
		>
			{prefillNote}
		</p>
	{/if}

	<!-- Prompt row. Stacked below `sm` for 390 px (P2-4); see the image form. -->
	<div class="flex flex-col gap-3 sm:flex-row">
		<div class="min-w-0 flex-1">
			<Label class="sr-only" for="vid-prompt">Prompt</Label>
			<Textarea
				id="vid-prompt"
				placeholder={sourceImage
					? 'Describe the motion — e.g. "the camera slowly pushes in as the leaves move"'
					: 'Describe the video you want to generate...'}
				bind:value={prompt}
				onkeydown={handleKeydown}
				rows={2}
				class="resize-none border-0 bg-transparent px-0 text-base shadow-none focus-visible:ring-0"
			/>
			<!--
				NOT `disabled={!!sourceImage}` ANY MORE (P1-2). The prompt box used to
				be disabled whenever an image was attached, but `prompt` is MANDATORY
				on the endpoint that actually performs img2vid, so the one supported
				request could not be built from this form at all.
			-->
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
					disabled={blockingReason !== null}
					title={blockingReason ?? undefined}
					aria-describedby={blockingReason ? 'generate-blocked-reason' : undefined}
					class="h-11 w-full sm:h-full sm:w-auto sm:min-w-[120px]"
				>
					<Film class="mr-2 h-4 w-4" />
					{sourceImage ? 'Img2Vid' : 'Generate'}
				</Button>
			{/if}
		</div>
	</div>

	<!-- Compact settings row -->
	<div class="mt-3 flex flex-wrap items-center gap-3 border-t pt-3">
		<!--
			SIZE IS A PICKER FOR LTX-2.5 TEXT-TO-VIDEO (per-request override),
			and a read-out everywhere else. See the note on `sizeToSend`: with an
			image the server refuses a mismatch rather than reframing the picture,
			and a continuation must match the carried tail, so both stay read-outs.
		-->
		<div class="flex items-center gap-2">
			<Label class="shrink-0 text-xs text-muted-foreground" for="vid-size">Size</Label>
			{#if renderSizePicker && renderSizeKnown}
				<select
					id="vid-size"
					data-testid="video-size-picker"
					bind:value={renderSize}
					class="rounded-md border bg-muted/40 px-2 py-1 text-xs tabular-nums"
					title="Render size for this clip. Each side must be a multiple of 32; the server validates against the loaded model."
				>
					{#each RENDER_SIZE_PRESETS as preset (preset)}
						<option value={preset}>{preset}{preset === nativeSize ? ' · default' : ''}</option>
					{/each}
					{#if nativeSize && !RENDER_SIZE_PRESETS.includes(nativeSize as (typeof RENDER_SIZE_PRESETS)[number])}
						<option value={nativeSize}>{nativeSize} · default</option>
					{/if}
				</select>
			{:else}
				<output
					id="vid-size"
					data-testid="video-size-readout"
					class="rounded-md border bg-muted/40 px-2 py-1 text-xs tabular-nums"
					title={nativeSize
						? sourceImage
							? 'The conditioning image is resized to this.'
								: 'This model renders at a resolution fixed when it was loaded.'
						: 'No video model is loaded, so the render size is not known yet.'}
				>
					{effectiveSize ?? nativeSize ?? 'unknown'}
				</output>
			{/if}
		</div>

		<!--
			Frames stepper. The "-"/"+" buttons walk the server's enumerated list,
			so they can only ever land on a count the loaded model accepts; typing
			is allowed but snaps to the nearest valid count on commit, and the
			adjustment is announced below rather than applied silently.
		-->
		<div class="flex items-center gap-2">
			<Label class="shrink-0 text-xs text-muted-foreground" for="vid-frames">Frames</Label>
			<div class="flex items-center">
				<Button
					variant="outline"
					size="sm"
					class="h-8 w-8 rounded-r-none p-0"
					aria-label="Fewer frames"
					disabled={!framesKnown || frames === null || frames <= validFrames[0]}
					onclick={() => stepFrames(-1)}
				>
					<Minus class="h-3 w-3" />
				</Button>
				<Input
					id="vid-frames"
					type="text"
					inputmode="numeric"
					aria-label="Frames"
					disabled={!framesKnown}
					bind:value={framesDraft}
					onblur={commitFramesDraft}
					onkeydown={handleFramesKeydown}
					class="h-8 w-[56px] rounded-none border-x-0 text-center text-xs"
				/>
				<Button
					variant="outline"
					size="sm"
					class="h-8 w-8 rounded-l-none p-0"
					aria-label="More frames"
					disabled={!framesKnown ||
						frames === null ||
						frames >= validFrames[validFrames.length - 1]}
					onclick={() => stepFrames(1)}
				>
					<Plus class="h-3 w-3" />
				</Button>
			</div>
			<!--
				Seconds as a DERIVED READ-OUT beside the frame stepper, per the
				remediation plan's §4.2 call: operators keep frames, which is the
				number that governs VRAM and the API, and anyone thinking in
				duration gets their answer without a translation layer in between.
			-->
			{#if frames !== null && fps > 0}
				<span data-testid="frames-seconds" class="text-xs text-muted-foreground tabular-nums">
					≈{(frames / fps).toFixed(1)}s
				</span>
			{/if}
		</div>

		<div class="flex items-center gap-2">
			<Label class="shrink-0 text-xs text-muted-foreground" for="vid-fps">FPS</Label>
			<Input
				id="vid-fps"
				aria-label="Frames per second"
				data-testid="vid-fps"
				type="number"
				min={limits.fps?.min ?? 1}
				max={limits.fps?.max ?? 60}
				bind:value={fps}
				onblur={() => (fps = clampField('FPS', fps, limits.fps ?? { min: 1, max: 60 }, 8))}
				class="h-8 w-[55px] text-xs"
			/>
		</div>

		<div class="flex items-center gap-2">
			<Label class="shrink-0 text-xs text-muted-foreground" for="vid-steps">Steps</Label>
			<Input
				id="vid-steps"
				aria-label="Denoising steps"
				data-testid="vid-steps"
				type="number"
				min={limits.steps.min}
				max={limits.steps.max}
				bind:value={steps}
				onblur={() => (steps = clampField('Steps', steps, limits.steps, 30))}
				class="h-8 w-[70px] text-xs"
			/>
		</div>

		<div class="flex items-center gap-2">
			<Label class="shrink-0 text-xs text-muted-foreground" for="vid-cfg">CFG</Label>
			<Input
				id="vid-cfg"
				aria-label="Classifier-free guidance scale"
				data-testid="vid-cfg"
				type="number"
				min={limits.cfgScale.min}
				max={limits.cfgScale.max}
				step={0.5}
				bind:value={cfgScale}
				onblur={() => (cfgScale = clampField('CFG', cfgScale, limits.cfgScale, 7))}
				class="h-8 w-[70px] text-xs"
			/>
		</div>

		<!-- Source image upload. A real button, not a bare <label>. -->
		{#if !sourceImage}
			<Button
				variant="ghost"
				size="sm"
				class="h-8 gap-1.5 px-2 text-xs text-muted-foreground hover:text-foreground"
				onclick={() => fileInput?.click()}
				data-testid="img2vid-attach"
				title="Attach a picture and it becomes the clip's first frame; your prompt then describes how it moves. The clip is rendered at this model's own resolution."
				aria-describedby="img2vid-explanation"
			>
				<Upload class="h-3.5 w-3.5" />
				<span>Animate an image</span>
			</Button>
			<!--
				P2-12: the upload affordance said what it took, never what it DID.
				"Animate an image" does not tell an operator that the picture becomes
				frame one, that the prompt changes meaning from "what to render" to
				"how it moves", or that the size is the model's rather than theirs.
				Carried on the button as a title and as an sr-only description so it
				is available to a screen reader and on touch, where there is no hover.
			-->
			<span id="img2vid-explanation" class="sr-only" data-testid="img2vid-explanation">
				Attach a picture and it becomes the clip's first frame; your prompt then describes how it
				moves. The clip is rendered at this model's own resolution, not the picture's.
			</span>
			<input
				bind:this={fileInput}
				type="file"
				accept={ACCEPTED_IMAGE_TYPES.join(',')}
				class="hidden"
				aria-label="Choose an image to animate"
				onchange={handleImageUpload}
			/>
		{/if}

		<Button
			variant="ghost"
			size="sm"
			class="ml-auto h-8 gap-1 px-2 text-xs text-muted-foreground hover:text-foreground"
			aria-expanded={showAdvanced}
			onclick={() => (showAdvanced = !showAdvanced)}
		>
			{showAdvanced ? 'Less' : 'More'}
			{#if showAdvanced}
				<ChevronUp class="h-3 w-3" />
			{:else}
				<ChevronDown class="h-3 w-3" />
			{/if}
		</Button>
	</div>

	<!--
		Whatever the UI changed, it says so. The server refuses to round a frame
		count because a clip of a different length coming back unannounced is the
		worse failure; the UI holds to the same rule for the value it snapped.
	-->
	{#if blockingReason}
		<p
			id="generate-blocked-reason"
			data-testid="generate-blocked-reason"
			role="status"
			class="mt-2 text-xs text-muted-foreground"
		>
			{blockingReason}
		</p>
	{/if}

	{#if framesNotice}
		<p
			data-testid="frames-notice"
			role="status"
			class="mt-2 text-xs text-amber-600 dark:text-amber-500"
		>
			{framesNotice}
		</p>
	{:else if framesUnavailable}
		<!--
			Finding 20. Muted, not red: nothing has failed. The server told us the
			honest thing -- `valid: []` alongside `valid_up_to: 0`, which since
			Phase 4 no longer contradict each other -- and this is that answer in
			the user's words, saying whether it is worth waiting out.
		-->
		<p data-testid="frames-unavailable" role="status" class="mt-2 text-xs text-muted-foreground">
			{framesUnavailable}
		</p>
	{:else if framesKnown && constraint?.model_type && framesCeiling !== null}
		<p data-testid="frames-hint" class="mt-2 text-xs text-muted-foreground">
			<!--
				`framesCeiling` comes from `valid`, not from `valid_up_to`. On a
				server before the F2 fix those disagreed -- valid ran 1..61 while
				valid_up_to said 128 -- and THIS LINE is what rendered the wrong one,
				so a user was promised 128 and met a 400 at 62.
			-->
			<!--
				P3 review 4.3: "up to N at M steps" was true while the working pool
				was linear in the step count. Scoping the arena per step made it
				step-invariant, so qualifying the ceiling by a step count is now
				false advice -- a user who lowers steps to reach a higher frame
				count gets the same refusal. `valid_is_step_dependent: false` is
				the server saying so; an older server that omits the field still
				gets the old, then-correct sentence.
			-->
			{constraint.model_type} accepts {validFrames.length} frame counts, up to {framesCeiling}{#if constraint.valid_is_step_dependent !== false && constraint.valid_at_steps}{' '}at
				{constraint.valid_at_steps} steps{/if}.
		</p>
	{/if}

	<!-- P2-5: what was clamped and to what. See the image form. -->
	{#if clampNote}
		<p
			class="mt-2 text-xs text-amber-600 dark:text-amber-500"
			role="status"
			data-testid="vid-clamp-note"
		>
			{clampNote}
		</p>
	{/if}

	<!-- Advanced settings (collapsed by default) -->
	{#if showAdvanced}
		<div class="mt-3 flex flex-wrap items-end gap-4 border-t pt-3">
			<div class="space-y-1">
				<Label class="text-xs text-muted-foreground" for="vid-negative">Negative Prompt</Label>
				<!--
					Enabled with an image attached. It is a field on the endpoint
					img2vid actually uses, and the old form disabled it for the same
					wrong reason it disabled the prompt.
				-->
				<Input
					id="vid-negative"
					placeholder="What to avoid..."
					bind:value={negativePrompt}
					class="h-8 w-full text-xs sm:w-[280px]"
				/>
			</div>
			<div class="space-y-1">
				<Label class="text-xs text-muted-foreground" for="vid-seed">Seed (-1 = random)</Label>
				<Input
					id="vid-seed"
					aria-label="Seed, -1 for random"
					data-testid="vid-seed"
					type="number"
					min={-1}
					bind:value={seed}
					onblur={() =>
						(seed = clampField('Seed', seed, { min: -1, max: Number.MAX_SAFE_INTEGER }, -1))}
					class="h-8 w-full text-xs sm:w-[120px]"
				/>
			</div>
		</div>
	{/if}
</fieldset>
