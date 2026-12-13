import { describe, it, expect } from 'vitest';
import {
	IMAGE_TRAINING_DRAFT_KEY,
	readImageTrainingDraft,
	writeImageTrainingDraft,
	sanitizeImageTrainingDraft
} from '$lib/services/image-training-draft';
const draft = {
	recipe: {
		batch: 'uploaded-batch',
		base_model: 'krea.gguf',
		output_name: 'character',
		steps: 200,
		checkpoint_keep: 0,
		warmup_steps: 0,
		scope: 'full' as const,
		cache_mode: 'taps' as const
	},
	datasetName: 'Character v1',
	purpose: 'position' as const,
	selectedJob: 'job_42',
	evaluationPrompt: 'dog left of chair',
	evaluationSeed: 0,
	strength: 0
};
describe('durable image training drafts', () => {
	it('roundtrips recipe, uploaded batch and explicit zeros', () => {
		const map = new Map<string, string>();
		const storage = {
			getItem: (k: string) => map.get(k) ?? null,
			setItem: (k: string, v: string) => {
				map.set(k, v);
			}
		};
		expect(writeImageTrainingDraft(storage, draft)).toBe(true);
		expect(readImageTrainingDraft(storage)).toEqual(draft);
	});
	it.each(['official', 'full', 'attention'] as const)('preserves explicit %s scope', (scope) => {
		expect(
			sanitizeImageTrainingDraft({ ...draft, recipe: { ...draft.recipe, scope } })?.recipe.scope
		).toBe(scope);
	});
	it('never persists blobs, extra fields, live job results ', () => {
		let saved = '';
		writeImageTrainingDraft(
			{
				setItem: (_k, v) => {
					saved = v;
				}
			},
			{
				...draft,
				uploads: [{ image: 'SECRET_BASE64' }],
				status: 'completed',
				recipe: { ...draft.recipe, image: 'SECRET_BASE64' }
			} as typeof draft
		);
		expect(saved).not.toContain('SECRET_BASE64');
		expect(saved).not.toContain('completed');
		expect(JSON.parse(saved).draft.recipe.batch).toBe('uploaded-batch');
	});
	it('ignores damaged/unknown-version records and handles storage denial', () => {
		for (const value of ['{', 'null', JSON.stringify({ version: 2, draft })])
			expect(readImageTrainingDraft({ getItem: () => value })).toBeNull();
		expect(
			writeImageTrainingDraft(
				{
					setItem: () => {
						throw new Error('QuotaExceeded');
					}
				},
				draft
			)
		).toBe(false);
		expect(
			readImageTrainingDraft({
				getItem: () => {
					throw new Error('SecurityError');
				}
			})
		).toBeNull();
	});
	it('does not coerce strings or nonfinite recipe numbers', () => {
		const clean = sanitizeImageTrainingDraft({
			...draft,
			recipe: { ...draft.recipe, steps: '200', rank: Infinity }
		})!;
		expect(clean.recipe.steps).toBeUndefined();
		expect(clean.recipe.rank).toBeUndefined();
		expect(clean.recipe.checkpoint_keep).toBe(0);
	});
});
