import { describe, expect, it } from 'vitest';
import {
	diffusionDisplayName,
	diffusionModelApiId,
	diffusionNameHidesExtension,
	isValidModelName,
	normalizeModelName
} from '$lib/utils/model-names';

describe('normalizeModelName', () => {
	it('preserves Hugging Face org/model format (single slash)', () => {
		// Single slash is treated as Hugging Face format and preserved
		expect(normalizeModelName('meta-llama/Llama-3.1-8B')).toBe('meta-llama/Llama-3.1-8B');
		expect(normalizeModelName('models/model-name-1')).toBe('models/model-name-1');
	});

	it('extracts filename from multi-segment paths', () => {
		// Multiple slashes -> extract just the filename
		expect(normalizeModelName('path/to/model/model-name-2')).toBe('model-name-2');
		expect(normalizeModelName('/absolute/path/to/model')).toBe('model');
	});

	it('extracts filename from backslash paths', () => {
		expect(normalizeModelName('C\\Models\\model-name-1')).toBe('model-name-1');
		expect(normalizeModelName('path\\to\\model\\model-name-2')).toBe('model-name-2');
	});

	it('handles mixed path separators', () => {
		expect(normalizeModelName('path/to\\model/model-name-2')).toBe('model-name-2');
	});

	it('returns simple names as-is', () => {
		expect(normalizeModelName('simple-model')).toBe('simple-model');
		expect(normalizeModelName('model-name-2')).toBe('model-name-2');
	});

	it('trims whitespace', () => {
		expect(normalizeModelName('  model-name  ')).toBe('model-name');
	});

	it('returns empty string for empty input', () => {
		expect(normalizeModelName('')).toBe('');
		expect(normalizeModelName('   ')).toBe('');
	});
});

describe('isValidModelName', () => {
	it('returns true for valid names', () => {
		expect(isValidModelName('model')).toBe(true);
		expect(isValidModelName('path/to/model.bin')).toBe(true);
	});

	it('returns false for empty values', () => {
		expect(isValidModelName('')).toBe(false);
		expect(isValidModelName('   ')).toBe(false);
	});
});

// ---------------------------------------------------------------------------
// P3-6 — THE NAME ON SCREEN IS NOT THE NAME THE API WANTS.
//
// The diffusion pickers show `flux1-dev-q4_k_m`; `POST /v1/images/generations`
// wants `flux1-dev-q4_k_m.gguf`. A user who copies what they can see gets a
// model-not-found with nothing explaining the difference. Three files each held
// their own copy of the strip regex, so the display convention had quietly
// become an API contract in three places.
//
// THE BITE: make `diffusionModelApiId` strip the extension too and the round
// trip below collapses -- display and id become the same string and the copy
// control starts handing out the value that does not work.
// ---------------------------------------------------------------------------
describe('diffusion model display name vs API id (P3-6)', () => {
	const model = { id: 'flux1-dev-q4_k_m.gguf', path: '/models/diffusion/flux1-dev-q4_k_m.gguf' };

	it('shows the filename without its extension', () => {
		expect(diffusionDisplayName(model)).toBe('flux1-dev-q4_k_m');
	});

	it('sends the filename WITH its extension, and never the full path', () => {
		expect(diffusionModelApiId(model)).toBe('flux1-dev-q4_k_m.gguf');
		expect(diffusionModelApiId(model)).not.toContain('/');
	});

	it('the two differ, which is exactly why a copy control is needed', () => {
		expect(diffusionDisplayName(model)).not.toBe(diffusionModelApiId(model));
		expect(diffusionNameHidesExtension(model)).toBe(true);
	});

	it('handles safetensors as well as gguf', () => {
		const st = { id: 'sd35.safetensors', path: '/m/sd35.safetensors' };
		expect(diffusionDisplayName(st)).toBe('sd35');
		expect(diffusionModelApiId(st)).toBe('sd35.safetensors');
	});

	it('says nothing is hidden when there is no extension to hide', () => {
		const bare = { id: 'my-model', path: '/m/my-model' };
		expect(diffusionNameHidesExtension(bare)).toBe(false);
		expect(diffusionDisplayName(bare)).toBe(diffusionModelApiId(bare));
	});

	it('falls back to the id when there is no path', () => {
		expect(diffusionModelApiId({ id: 'a.gguf' })).toBe('a.gguf');
		expect(diffusionDisplayName({ id: 'a.gguf' })).toBe('a');
	});

	it('does not strip a dot that is not an extension', () => {
		const dotted = { id: 'llama-3.2-vision.gguf', path: '/m/llama-3.2-vision.gguf' };
		expect(diffusionDisplayName(dotted)).toBe('llama-3.2-vision');
	});
});
