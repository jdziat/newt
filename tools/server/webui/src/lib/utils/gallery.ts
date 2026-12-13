import { videoArtifact } from '$lib/services/video-artifacts';
/** Gallery metadata and local previews. Remote image bytes load on demand in GalleryImage. */
import type { StoredGeneration } from '$lib/types/api';
import { imageArtifact, artifactMessage } from '$lib/services/image-artifacts';

export type GalleryTypeFilter = 'all' | 'image' | 'video';

export interface GalleryFilters {
	type: GalleryTypeFilter;
	/** Exact `model` string, or '' for every model. */
	model: string;
	/** Case-insensitive substring over prompt and revised prompt. */
	query: string;
}

export const EMPTY_GALLERY_FILTERS: GalleryFilters = { type: 'all', model: '', query: '' };

/** Display name for a `model` that may be a full filesystem path. */
export function modelDisplayName(model: string | undefined): string {
	if (!model) return 'unknown model';
	const base = model.split(/[\\/]/).pop() ?? model;
	return base.replace(/\.gguf$/i, '') || model;
}

/** Whether local bytes or a validated server image descriptor are available. */
export function hasArtifact(generation: StoredGeneration): boolean {
	if (generation.type === 'image') {
		return Boolean(generation.images?.[0] || generation.thumbnail || imageArtifact(generation));
	}
	return Boolean(generation.videoData || generation.frameData?.[0] || generation.thumbnail || videoArtifact(generation));
}

/** The base64 payload to show as a still, or null when there is none. */
export function thumbnailSource(generation: StoredGeneration): string | null {
	const raw =
		generation.thumbnail ||
		(generation.type === 'image' ? generation.images?.[0] : generation.frameData?.[0]) ||
		null;
	if (!raw) return null;
	return `data:image/png;base64,${raw}`;
}

/** The playable mp4 for a video this browser holds, or null. */
export function videoSource(generation: StoredGeneration): string | null {
	if (generation.type !== 'video' || !generation.videoData) return null;
	return `data:video/mp4;base64,${generation.videoData}`;
}

/**
 * What a grid cell should show. ONE FUNCTION, so the grid and the detail panel
 * cannot disagree about whether an artifact exists.
 *
 * Phase-5 review finding 3 (MEDIUM-HIGH): they did disagree, on every real
 * video. `thumbnailSource` consulted `thumbnail` then `frameData[0]`, and the
 * video store sets `thumbnail` FROM `frameData` — which the server populates
 * only for `response_format=frames` or the FFmpeg-missing fallback, while the
 * client always asks for `b64_json`. So every successfully encoded clip the
 * browser was holding and could play rendered as the muted "artifact not
 * retained" record in the grid, beside a detail panel that said "held in this
 * browser" and offered a working Download.
 *
 * A video with no still frame is not artifact-less: it is a video. The cell
 * renders the mp4 itself at `preload="metadata"`, which paints its first frame
 * and fetches no more than it needs — the browser's own poster, from bytes
 * already in memory, with no decode of the whole clip.
 *
 * INVARIANT, asserted by test: `kind === 'none'` exactly when
 * `hasArtifact(generation)` is false.
 */
export type GalleryPreview =
	| { kind: 'image'; src: string }
	| { kind: 'remote-image'; src: null }
	| { kind: 'video'; src: string }
	| { kind: 'remote-video'; src: null }
	| { kind: 'none'; src: null };

/**
 * LOCAL BYTES FIRST, THEN THE SERVER, THEN THE TRUTH.
 *
 * `remote-*` means "the server is holding this and the component should fetch
 * it"; `none` means the row records a render whose bytes are gone. Until the
 * clip store existed, a video row with no local bytes could only be `none`, so
 * a library opened on another machine was a wall of placeholders even while the
 * server held every file.
 */
export function galleryPreview(generation: StoredGeneration): GalleryPreview {
	const still = thumbnailSource(generation);
	if (still) return { kind: 'image', src: still };
	const video = videoSource(generation);
	if (video) return { kind: 'video', src: video };
	if (imageArtifact(generation)) return { kind: 'remote-image', src: null };
	if (videoArtifact(generation)) return { kind: 'remote-video', src: null };
	return { kind: 'none', src: null };
}

/**
 * `created` is UNIX **seconds** everywhere in this API — the server writes it
 * with `duration_cast<seconds>` (`server-video.cpp:936`,
 * `server-diffusion.cpp:514`) into both the response body and the `created_at`
 * column, and the local store copies the response value verbatim.
 *
 * Phase-5 review finding 4 (MEDIUM): `new Date(created)` treats it as
 * milliseconds, so every rendered timestamp read 1 January 1970. Sorting was
 * unaffected, being relative, which is why it survived to review.
 */
export function createdAtMs(createdSeconds: number): number {
	return createdSeconds * 1000;
}

export function formatCreated(createdSeconds: number): string {
	if (!Number.isFinite(createdSeconds) || createdSeconds <= 0) return '—';
	return new Date(createdAtMs(createdSeconds)).toLocaleString();
}

/** Every distinct model in a set of generations, sorted for a stable dropdown. */
export function modelsInGallery(generations: StoredGeneration[]): string[] {
	const seen = new Set<string>();
	for (const g of generations) {
		if (g.model) seen.add(g.model);
	}
	return [...seen].sort((a, b) => modelDisplayName(a).localeCompare(modelDisplayName(b)));
}

/** Apply the filter set. Newest first, which is the order history arrives in. */
export function filterGallery(
	generations: StoredGeneration[],
	filters: GalleryFilters
): StoredGeneration[] {
	const query = filters.query.trim().toLowerCase();

	return generations
		.filter((g) => {
			if (filters.type !== 'all' && g.type !== filters.type) return false;
			if (filters.model && g.model !== filters.model) return false;
			if (query) {
				const haystack = `${g.prompt} ${g.revised_prompt ?? ''}`.toLowerCase();
				if (!haystack.includes(query)) return false;
			}
			return true;
		})
		.slice()
		.sort((a, b) => b.created - a.created);
}

/**
 * One labelled metadata row for the detail view.
 *
 * `absent` marks a field the server genuinely does not have rather than one
 * that happens to be empty -- the detail panel renders those greyed with an
 * explanation instead of pretending a zero is a value.
 */
export interface MetadataRow {
	label: string;
	value: string;
	absent?: boolean;
	/** Why it is absent, when it is. */
	note?: string;
}

export function generationMetadata(generation: StoredGeneration): MetadataRow[] {
	const rows: MetadataRow[] = [];
	const push = (label: string, value: string | number | null | undefined, note?: string) => {
		if (value === null || value === undefined || value === '' || value === -1) {
			rows.push({ label, value: '—', absent: true, note });
		} else {
			rows.push({ label, value: String(value) });
		}
	};

	push('Model', generation.model ? modelDisplayName(generation.model) : undefined);
	if (generation.lora) {
		const adapter = generation.lora.path ?? generation.lora.name;
		push(
			'LoRA',
			adapter ? `${modelDisplayName(adapter)} (scale ${generation.lora.scale})` : 'none'
		);
	}
	rows.push({ label: 'Prompt', value: generation.prompt || '—', absent: !generation.prompt });
	if (generation.revised_prompt) {
		rows.push({ label: 'Revised prompt', value: generation.revised_prompt });
	} else {
		rows.push({
			label: 'Revised prompt',
			value: '—',
			absent: true,
			note: 'the prompt enhancer did not run, or this row came from server history — a revised prompt is not persisted'
		});
	}
	if (generation.negative_prompt) {
		rows.push({ label: 'Negative prompt', value: generation.negative_prompt });
	}
	push(
		'Seed',
		generation.seed >= 0 ? generation.seed : undefined,
		'this render used a random seed, so it cannot be reproduced exactly'
	);
	push('Steps', generation.steps || undefined);
	push('CFG scale', generation.cfg_scale || undefined);
	if (generation.sampler)
		push(
			'Sampler',
			generation.sampler === 'euler_ancestral' ? 'Euler Ancestral (experimental)' : 'Euler'
		);
	if (generation.sampler === 'euler_ancestral') push('Ancestral noise (eta)', generation.eta);
	push(
		'Size',
		generation.size || undefined,
		generation.type === 'video'
			? 'the server discards a requested size for text-to-video and does not record the rendered one'
			: undefined
	);
	if (generation.requested_size && generation.requested_size !== generation.size) {
		rows.push({ label: 'Requested size', value: generation.requested_size });
	}
	if (generation.type === 'video') {
		push('Frames', generation.frames ?? undefined);
		push('FPS', generation.fps ?? undefined);
		rows.push({
			label: 'Audio',
			value: generation.audio
				? generation.audio_in_container
					? 'in container'
					: 'separate'
				: 'none'
		});
	}
	rows.push({
		label: 'Created',
		value: formatCreated(generation.created)
	});
	if (generation.status) {
		rows.push({ label: 'Status', value: generation.status });
	}
	if (generation.error) {
		rows.push({ label: 'Error', value: generation.error });
	}
	rows.push({
		label: 'Artifact',
		value: hasArtifact(generation)
			? thumbnailSource(generation) || videoSource(generation)
				? 'held in this browser'
				: 'retained on this server'
			: artifactMessage(generation),
		absent: !hasArtifact(generation)
	});

	return rows;
}

/**
 * Are these two rows comparable side by side, and is the video playback
 * synchronisable?
 */
/**
 * The rows that differ between two generations, PAIRED BY LABEL.
 *
 * Phase-5 review finding 2 (MEDIUM): this used to zip `rowsA[i]` with
 * `rowsB[i]`. `generationMetadata` emits a VARIABLE-LENGTH list — `Negative
 * prompt`, `Requested size`, `Status` and `Error` are conditional, and
 * `Frames`/`FPS`/`Audio` are video-only — so one row having a negative prompt
 * shifted every later row by one and the panel printed B's steps under "Seed",
 * B's cfg under "Steps", and so on, confidently, under correct-looking labels.
 * A mixed image/video compare was misaligned by construction. This is the
 * panel whose entire purpose is "the one line that explains the difference".
 *
 * Union of labels in A's order then B's remainder, so a field only one side has
 * still appears — with an em dash on the side that does not have it, which is
 * itself a difference worth seeing.
 */
export interface CompareRow {
	label: string;
	left: string;
	right: string;
}

export function comparedRows(a: StoredGeneration, b: StoredGeneration): CompareRow[] {
	const rowsA = generationMetadata(a);
	const rowsB = generationMetadata(b);
	const byLabelA = new Map(rowsA.map((r) => [r.label, r.value]));
	const byLabelB = new Map(rowsB.map((r) => [r.label, r.value]));

	const labels: string[] = [];
	for (const r of rowsA) labels.push(r.label);
	for (const r of rowsB) if (!byLabelA.has(r.label)) labels.push(r.label);

	const out: CompareRow[] = [];
	for (const label of labels) {
		const left = byLabelA.get(label) ?? '—';
		const right = byLabelB.get(label) ?? '—';
		if (left !== right) out.push({ label, left, right });
	}
	return out;
}

export function compareMode(a: StoredGeneration, b: StoredGeneration): 'video' | 'image' | 'mixed' {
	if (a.type === 'video' && b.type === 'video') return 'video';
	if (a.type === 'image' && b.type === 'image') return 'image';
	return 'mixed';
}

/**
 * Toggle a generation in and out of the compare selection.
 *
 * Capped at two, and the cap DROPS THE OLDEST rather than refusing the click:
 * a compare picker that silently ignores your third selection reads as broken.
 */
export function toggleCompare(selection: string[], id: string): string[] {
	if (selection.includes(id)) {
		return selection.filter((x) => x !== id);
	}
	return [...selection, id].slice(-2);
}

// ── Tweak and regenerate ────────────────────────────────────────────────────

/**
 * The settings a form is pre-filled with, from any past generation.
 *
 * `seed` is the point of the whole feature: the same seed with one changed
 * parameter is the iteration loop the design review called the product's
 * missing heart. A row whose seed was random (-1) cannot be reproduced, and
 * this says so with `seedKnown: false` rather than prefilling a -1 that looks
 * like a value.
 */
export interface GenerationPrefill {
	sampler?: 'euler' | 'euler_ancestral';
	eta?: number;
	type: 'image' | 'video';
	prompt: string;
	negativePrompt: string;
	size: string;
	steps: number;
	cfgScale: number;
	seed: number;
	seedKnown: boolean;
	frames: number | null;
	fps: number | null;
	/** Image only. 0 means whole-image denoising. */
	denoiseTileSize: number;
	/**
	 * True when the source render was conditioned on an uploaded image.
	 *
	 * Phase-5 review finding 9: `image_conditioned` IS persisted, the image
	 * itself is not, and reusing the seed of an img2vid render therefore
	 * produces a completely different clip. The data needed to warn was right
	 * there and nothing said anything. It is carried so the form can SAY SO —
	 * the same shape as the frames refusal, which the review accepted precisely
	 * because it disclosed rather than guessed.
	 */
	imageConditioned: boolean;
	/** For the "these settings came from …" line the form shows. */
	sourceId: string;
	sourceModel?: string;
}

export function prefillFromGeneration(generation: StoredGeneration): GenerationPrefill {
	const seedKnown = typeof generation.seed === 'number' && generation.seed >= 0;
	return {
		type: generation.type,
		prompt: generation.prompt ?? '',
		negativePrompt: generation.negative_prompt ?? '',
		size: generation.size ?? '',
		steps: generation.steps > 0 ? generation.steps : 0,
		cfgScale: generation.cfg_scale > 0 ? generation.cfg_scale : 0,
		seed: seedKnown ? generation.seed : -1,
		seedKnown,
		frames: generation.frames ?? null,
		fps: generation.fps ?? null,
		denoiseTileSize: generation.denoise_tile_size ?? 0,
		sampler: generation.sampler,
		eta: generation.eta,
		imageConditioned: generation.image_conditioned === true,
		sourceId: generation.id,
		sourceModel: generation.model
	};
}

/** The route a prefill should be applied on. */
export function prefillRoute(prefill: GenerationPrefill): string {
	return prefill.type === 'video' ? '#/videos' : '#/images';
}
