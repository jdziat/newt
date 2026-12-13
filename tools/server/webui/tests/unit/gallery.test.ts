import { describe, expect, it } from 'vitest';
import {
	comparedRows,
	createdAtMs,
	formatCreated,
	galleryPreview,
	videoSource,
	compareMode,
	filterGallery,
	generationMetadata,
	hasArtifact,
	modelDisplayName,
	modelsInGallery,
	prefillFromGeneration,
	prefillRoute,
	thumbnailSource,
	toggleCompare
} from '../../src/lib/utils/gallery';
import type { StoredGeneration } from '../../src/lib/types/api';

/**
 * P2-11 — gallery, compare, seed reuse. The pure half.
 */

function gen(over: Partial<StoredGeneration> = {}): StoredGeneration {
	return {
		id: 'img-1',
		type: 'image',
		prompt: 'a red barn',
		negative_prompt: '',
		size: '512x512',
		steps: 20,
		cfg_scale: 7,
		seed: 1234,
		created: 1000,
		images: ['QUJD'],
		...over
	};
}

describe('hasArtifact — the distinction the whole Gallery hangs on', () => {
	it('is true for an image this browser rendered', () => {
		expect(hasArtifact(gen())).toBe(true);
	});

	it('is true for a video with mp4 bytes', () => {
		expect(hasArtifact(gen({ type: 'video', images: undefined, videoData: 'AAA' }))).toBe(true);
	});

	it('is true for a video that fell back to frame PNGs', () => {
		expect(hasArtifact(gen({ type: 'video', images: undefined, frameData: ['AAA'] }))).toBe(true);
	});

	it('is FALSE for a server history row', () => {
		// The load-bearing case. The server records the generation but never
		// stored the bytes (`s3_key` is always written empty), so there is
		// nothing that will ever load. A grid cell must say so rather than
		// showing a spinner that never resolves or a broken image.
		expect(hasArtifact(gen({ fromServer: true, images: undefined }))).toBe(false);
	});

	it('is FALSE for an empty images array, not just a missing one', () => {
		expect(hasArtifact(gen({ images: [] }))).toBe(false);
	});
});

describe('thumbnailSource', () => {
	it('prefers an explicit thumbnail over the full image', () => {
		expect(thumbnailSource(gen({ thumbnail: 'THUMB' }))).toBe('data:image/png;base64,THUMB');
	});

	it('falls back to the first image', () => {
		expect(thumbnailSource(gen())).toBe('data:image/png;base64,QUJD');
	});

	it('uses the first frame for a video', () => {
		expect(thumbnailSource(gen({ type: 'video', images: undefined, frameData: ['F1', 'F2'] }))).toBe(
			'data:image/png;base64,F1'
		);
	});

	it('returns null rather than a broken data URI when there are no bytes', () => {
		expect(thumbnailSource(gen({ images: undefined }))).toBeNull();
	});
});

describe('galleryPreview — the grid and the detail panel cannot disagree', () => {
	// Review finding 3 (MEDIUM-HIGH): they did, on EVERY real video.
	// `thumbnailSource` consulted `thumbnail` then `frameData[0]`; the video
	// store sets `thumbnail` from `frameData`, which the server populates only
	// for `response_format=frames`, while the client always asks for
	// `b64_json`. So a clip the browser was holding and could play showed
	// "artifact not retained" in the grid beside a detail panel offering
	// Download.
	//
	// THE BITE: this pairs the grid's state to `hasArtifact`, which is what the
	// detail panel and the Download button consult. They cannot drift again
	// without failing here.
	const cases: Array<[string, StoredGeneration]> = [
		['a local image', gen()],
		['an mp4-only video', gen({ type: 'video', images: undefined, videoData: 'AAA' })],
		['a frames-only video', gen({ type: 'video', images: undefined, frameData: ['F1'] })],
		['a video with both', gen({ type: 'video', images: undefined, videoData: 'A', frameData: ['F'] })],
		['a thumbnail-only row', gen({ images: undefined, thumbnail: 'T' })],
		['a server-only image', gen({ fromServer: true, images: undefined })],
		['a server-only video', gen({ type: 'video', fromServer: true, images: undefined })],
		['an empty images array', gen({ images: [] })]
	];

	it.each(cases)('%s: preview kind is "none" exactly when hasArtifact is false', (_label, g) => {
		const preview = galleryPreview(g);
		expect(preview.kind === 'none').toBe(!hasArtifact(g));
	});

	it('shows an mp4-only video AS A VIDEO, not as a missing artifact', () => {
		// The exact regression. Before the fix this returned no preview at all.
		const v = gen({ type: 'video', images: undefined, videoData: 'AAA' });
		expect(galleryPreview(v)).toEqual({ kind: 'video', src: 'data:video/mp4;base64,AAA' });
	});

	it('prefers a still frame over decoding the clip when one exists', () => {
		const v = gen({ type: 'video', images: undefined, videoData: 'A', frameData: ['F1'] });
		expect(galleryPreview(v).kind).toBe('image');
	});

	it('is "none" only for a row with genuinely no bytes', () => {
		expect(galleryPreview(gen({ fromServer: true, images: undefined }))).toEqual({
			kind: 'none',
			src: null
		});
	});

	it('videoSource never claims an mp4 for an image', () => {
		expect(videoSource(gen())).toBeNull();
		expect(videoSource(gen({ type: 'video', images: undefined }))).toBeNull();
	});
});

describe('createdAtMs / formatCreated — `created` is UNIX SECONDS', () => {
	// Review finding 4 (MEDIUM): `new Date(created)` read it as milliseconds, so
	// every timestamp in the detail panel and in Compare said 1970. Sorting is
	// relative, which is why it survived.
	//
	// THE BITE: a known epoch. 1_756_500_000 s is 2025-08-29T20:40:00Z; read as
	// ms it is 1970-01-21.
	it('converts seconds to milliseconds', () => {
		expect(createdAtMs(1756500000)).toBe(1756500000000);
	});

	it('formats a real date, not 1970', () => {
		const out = formatCreated(1756500000);
		expect(out).not.toContain('1970');
		expect(new Date(createdAtMs(1756500000)).getUTCFullYear()).toBe(2025);
	});

	it('the metadata row uses it', () => {
		const row = generationMetadata(gen({ created: 1756500000 })).find(
			(r) => r.label === 'Created'
		);
		expect(row?.value).not.toContain('1970');
	});

	it('says nothing rather than 1970 for a missing timestamp', () => {
		expect(formatCreated(0)).toBe('—');
		expect(formatCreated(Number.NaN)).toBe('—');
	});
});

describe('comparedRows — paired BY LABEL, never by index', () => {
	// Review finding 2 (MEDIUM). `generationMetadata` emits a VARIABLE-LENGTH
	// list: Negative prompt / Requested size / Status / Error are conditional
	// and Frames / FPS / Audio are video-only. Zipping by index shifted every
	// row after a conditional one, so the panel printed B's steps under "Seed",
	// B's cfg under "Steps" — confidently, under correct-looking labels, in the
	// one panel whose entire purpose is naming the difference.
	//
	// THE BITE: the review's own reproduction, asserted.
	const a = gen({ id: 'a', seed: 111, negative_prompt: 'blurry', steps: 20, cfg_scale: 7 });
	const b = gen({ id: 'b', seed: 222, negative_prompt: '', steps: 20, cfg_scale: 7 });

	it('does not slide values under the wrong label when only one side has a field', () => {
		const rows = comparedRows(a, b);
		const byLabel = Object.fromEntries(rows.map((r) => [r.label, r]));

		expect(byLabel['Seed'], 'Seed must be a difference here').toBeTruthy();
		expect(byLabel['Seed'].left).toBe('111');
		expect(byLabel['Seed'].right).toBe('222');

		// The exact mislabelling from the review: B's steps appearing as B's seed.
		expect(byLabel['Seed'].right).not.toBe('20');
	});

	it('does not report identical fields as differing because of the shift', () => {
		const labels = comparedRows(a, b).map((r) => r.label);
		expect(labels).not.toContain('Steps');
		expect(labels).not.toContain('CFG scale');
		expect(labels).not.toContain('Size');
	});

	it('shows a field only one side has, with an em dash on the other', () => {
		const row = comparedRows(a, b).find((r) => r.label === 'Negative prompt');
		expect(row).toBeTruthy();
		expect(row?.left).toBe('blurry');
		expect(row?.right).toBe('—');
	});

	it('aligns a mixed image/video pair, which was misaligned by construction', () => {
		const img = gen({ id: 'i', seed: 1 });
		const vid = gen({ id: 'v', type: 'video', images: undefined, seed: 2, frames: 25, fps: 8 });
		const rows = comparedRows(img, vid);
		const byLabel = Object.fromEntries(rows.map((r) => [r.label, r]));

		expect(byLabel['Seed'].left).toBe('1');
		expect(byLabel['Seed'].right).toBe('2');
		// Video-only fields appear on the video side only.
		expect(byLabel['Frames']?.left).toBe('—');
		expect(byLabel['Frames']?.right).toBe('25');
	});

	it('reports nothing when two identical records are compared', () => {
		expect(comparedRows(a, { ...a, id: 'copy' })).toEqual([]);
	});
});

describe('modelDisplayName', () => {
	it('reduces a server-side filesystem path to a filename', () => {
		// The `model` column holds `diffusion_ctx.get_model_path()` for images.
		expect(modelDisplayName('/opt/llama/models/gen/sd15-q8_0.gguf')).toBe('sd15-q8_0');
	});

	it('leaves a bare id alone', () => {
		expect(modelDisplayName('ltx2-22b-distilled')).toBe('ltx2-22b-distilled');
	});

	it('says so when there is no model rather than rendering blank', () => {
		expect(modelDisplayName(undefined)).toBe('unknown model');
		expect(modelDisplayName('')).toBe('unknown model');
	});
});

describe('filterGallery', () => {
	const rows = [
		gen({ id: 'a', type: 'image', model: '/m/sd15.gguf', prompt: 'a red barn', created: 3 }),
		gen({ id: 'b', type: 'video', model: 'ltx2', prompt: 'a blue whale', created: 1 }),
		gen({ id: 'c', type: 'image', model: 'ltx2', prompt: 'a RED car', created: 2 })
	];

	it('returns everything with the default filters, newest first', () => {
		const out = filterGallery(rows, { type: 'all', model: '', query: '' });
		expect(out.map((r) => r.id)).toEqual(['a', 'c', 'b']);
	});

	it('filters by type', () => {
		expect(
			filterGallery(rows, { type: 'video', model: '', query: '' }).map((r) => r.id)
		).toEqual(['b']);
	});

	it('filters by exact model, not by display name', () => {
		// Two rows can display the same basename from different paths; grouping
		// must be on the string the server actually recorded.
		expect(filterGallery(rows, { type: 'all', model: 'ltx2', query: '' }).map((r) => r.id)).toEqual(
			['c', 'b']
		);
	});

	it('searches prompts case-insensitively', () => {
		expect(
			filterGallery(rows, { type: 'all', model: '', query: 'red' }).map((r) => r.id)
		).toEqual(['a', 'c']);
	});

	it('searches the revised prompt too', () => {
		// The enhancer's rewrite is what actually produced the artifact (P1-3), so
		// a search that ignores it cannot find the render by what it depicts.
		const withRevised = [gen({ id: 'r', prompt: 'x', revised_prompt: 'a cinematic red barn' })];
		expect(filterGallery(withRevised, { type: 'all', model: '', query: 'cinematic' })).toHaveLength(
			1
		);
	});

	it('combines filters', () => {
		expect(
			filterGallery(rows, { type: 'image', model: 'ltx2', query: 'car' }).map((r) => r.id)
		).toEqual(['c']);
	});

	it('does not mutate the input array order', () => {
		const input = [...rows];
		filterGallery(input, { type: 'all', model: '', query: '' });
		expect(input.map((r) => r.id)).toEqual(['a', 'b', 'c']);
	});
});

describe('modelsInGallery', () => {
	it('lists each model once, sorted by display name', () => {
		const rows = [
			gen({ id: '1', model: '/m/zeta.gguf' }),
			gen({ id: '2', model: 'alpha' }),
			gen({ id: '3', model: '/m/zeta.gguf' }),
			gen({ id: '4' })
		];
		expect(modelsInGallery(rows)).toEqual(['alpha', '/m/zeta.gguf']);
	});
});

describe('generationMetadata — the detail view', () => {
	it('carries prompt, seed, steps, cfg, size and model', () => {
		const rows = generationMetadata(gen({ model: '/m/sd15.gguf' }));
		const byLabel = Object.fromEntries(rows.map((r) => [r.label, r.value]));
		expect(byLabel['Model']).toBe('sd15');
		expect(byLabel['Prompt']).toBe('a red barn');
		expect(byLabel['Seed']).toBe('1234');
		expect(byLabel['Steps']).toBe('20');
		expect(byLabel['CFG scale']).toBe('7');
		expect(byLabel['Size']).toBe('512x512');
	});

	it('marks a random seed ABSENT with a reason, not as the number -1', () => {
		const row = generationMetadata(gen({ seed: -1 })).find((r) => r.label === 'Seed');
		expect(row?.absent).toBe(true);
		expect(row?.value).toBe('—');
		expect(row?.note).toContain('cannot be reproduced');
	});

	it('explains a missing revised prompt rather than omitting the row', () => {
		const row = generationMetadata(gen()).find((r) => r.label === 'Revised prompt');
		expect(row?.absent).toBe(true);
		expect(row?.note).toContain('not persisted');
	});

	it('explains a missing video size with the server-side reason', () => {
		// P1-4: the server discards `size` for text-to-video and records nothing.
		const row = generationMetadata(gen({ type: 'video', size: '', images: undefined })).find(
			(r) => r.label === 'Size'
		);
		expect(row?.absent).toBe(true);
		expect(row?.note).toContain('discards a requested size');
	});

	it('states plainly that a server row has no artifact', () => {
		const row = generationMetadata(gen({ fromServer: true, images: undefined })).find(
			(r) => r.label === 'Artifact'
		);
		expect(row?.value).toContain('not retained');
		expect(row?.absent).toBe(true);
	});

	it('adds frames, fps and audio only for video', () => {
		const image = generationMetadata(gen()).map((r) => r.label);
		expect(image).not.toContain('Frames');
		const video = generationMetadata(
			gen({ type: 'video', images: undefined, frames: 25, fps: 8 })
		).map((r) => r.label);
		expect(video).toContain('Frames');
		expect(video).toContain('FPS');
		expect(video).toContain('Audio');
	});
});

describe('compareMode', () => {
	it('is video only when BOTH are videos — that is what can be synchronised', () => {
		const v = gen({ type: 'video', images: undefined, videoData: 'A' });
		expect(compareMode(v, v)).toBe('video');
		expect(compareMode(gen(), gen())).toBe('image');
		expect(compareMode(gen(), v)).toBe('mixed');
		expect(compareMode(v, gen())).toBe('mixed');
	});
});

describe('toggleCompare', () => {
	it('adds a selection', () => {
		expect(toggleCompare([], 'a')).toEqual(['a']);
	});

	it('removes one already selected', () => {
		expect(toggleCompare(['a', 'b'], 'a')).toEqual(['b']);
	});

	it('caps at two by DROPPING THE OLDEST, not by ignoring the click', () => {
		// A picker that silently refuses your third selection reads as broken.
		expect(toggleCompare(['a', 'b'], 'c')).toEqual(['b', 'c']);
	});

	it('does not mutate the input', () => {
		const sel = ['a', 'b'];
		toggleCompare(sel, 'c');
		expect(sel).toEqual(['a', 'b']);
	});
});

describe('prefillFromGeneration — the iteration loop', () => {
	it('carries the exact seed, which is the whole point', () => {
		const p = prefillFromGeneration(gen({ seed: 987654 }));
		expect(p.seed).toBe(987654);
		expect(p.seedKnown).toBe(true);
	});

	it('carries prompt, negative prompt, size, steps and cfg', () => {
		const p = prefillFromGeneration(
			gen({ prompt: 'p', negative_prompt: 'n', size: '768x512', steps: 33, cfg_scale: 4.5 })
		);
		expect(p).toMatchObject({
			prompt: 'p',
			negativePrompt: 'n',
			size: '768x512',
			steps: 33,
			cfgScale: 4.5
		});
	});

	it('reports a random seed as NOT known rather than prefilling -1 as a value', () => {
		const p = prefillFromGeneration(gen({ seed: -1 }));
		expect(p.seedKnown).toBe(false);
		expect(p.seed).toBe(-1);
	});

	it('works on a server history row, which is the common case', () => {
		// Server rows carry seed/steps/cfg inside `params` and no pixels; the
		// store maps them onto StoredGeneration, so a prefill from one is exactly
		// as good as from a local render.
		const p = prefillFromGeneration(
			gen({ fromServer: true, images: undefined, seed: 42, steps: 28, size: '1024x1024' })
		);
		expect(p).toMatchObject({ seed: 42, seedKnown: true, steps: 28, size: '1024x1024' });
	});

	it('carries denoise tiling, which changes the render', () => {
		// Review finding 12: absent from StoredGeneration entirely, so "the exact
		// settings" was silently incomplete.
		expect(prefillFromGeneration(gen({ denoise_tile_size: 512 })).denoiseTileSize).toBe(512);
		expect(prefillFromGeneration(gen()).denoiseTileSize).toBe(0);
	});

	it('carries the img2vid conditioning FLAG so the form can say the image is gone', () => {
		// Review finding 9: `image_conditioned` is persisted, the image is not,
		// and reusing the seed without it produces a completely different clip.
		// Silence was the one wrong answer.
		expect(
			prefillFromGeneration(gen({ type: 'video', images: undefined, image_conditioned: true }))
				.imageConditioned
		).toBe(true);
		expect(prefillFromGeneration(gen()).imageConditioned).toBe(false);
	});

	it('records where the settings came from', () => {
		const p = prefillFromGeneration(gen({ id: 'img-xyz', model: 'sd15' }));
		expect(p.sourceId).toBe('img-xyz');
		expect(p.sourceModel).toBe('sd15');
	});

	it('does not turn a zero into a value the form would submit', () => {
		const p = prefillFromGeneration(gen({ steps: 0, cfg_scale: 0 }));
		expect(p.steps).toBe(0);
		expect(p.cfgScale).toBe(0);
	});

	it('routes to the surface that can regenerate it', () => {
		expect(prefillRoute(prefillFromGeneration(gen()))).toBe('#/images');
		expect(
			prefillRoute(prefillFromGeneration(gen({ type: 'video', images: undefined })))
		).toBe('#/videos');
	});
});


describe('Krea2 ancestral sampling metadata', () => {
	it('retains sampler, eta zero and seed zero through metadata and reuse', () => {
		const generation = gen({ sampler: 'euler_ancestral', eta: 0, seed: 0 });
		expect(prefillFromGeneration(generation)).toMatchObject({
			sampler: 'euler_ancestral',
			eta: 0,
			seed: 0,
			seedKnown: true
		});
		expect(generationMetadata(generation)).toEqual(
			expect.arrayContaining([
				expect.objectContaining({ label: 'Sampler', value: 'Euler Ancestral (experimental)' }),
				expect.objectContaining({ label: 'Ancestral noise (eta)', value: '0' })
			])
		);
	});
});
