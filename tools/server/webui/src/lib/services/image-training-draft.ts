import type { ImageTrainingRecipe } from './diffusion-training';

export const IMAGE_TRAINING_DRAFT_KEY = 'llama:image-training-draft:v1';
export interface ImageTrainingDraft {
	recipe: Partial<ImageTrainingRecipe>;
	datasetName: string;
	purpose: 'character' | 'position';
	selectedJob: string;
	evaluationPrompt: string;
	evaluationSeed?: number;
	strength?: number;
}
const record = (v: unknown): v is Record<string, unknown> =>
	!!v && typeof v === 'object' && !Array.isArray(v);
const text = (v: unknown) => (typeof v === 'string' ? v : '');
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const numericFields = [
	'steps',
	'rank',
	'alpha',
	'learning_rate',
	'batch_size',
	'resolution',
	'seed',
	'caption_dropout',
	'checkpoint_every_epochs',
	'checkpoint_keep',
	'warmup_steps'
] as const;
/** Explicit allowlist: files, base64, job results and arbitrary extra fields never enter storage. */
export function sanitizeImageTrainingDraft(value: unknown): ImageTrainingDraft | null {
	if (!record(value) || !record(value.recipe)) return null;
	const recipe: Partial<ImageTrainingRecipe> = {};
	for (const key of ['batch', 'base_model', 'output_name'] as const)
		if (typeof value.recipe[key] === 'string') recipe[key] = value.recipe[key];
	for (const key of numericFields) if (finite(value.recipe[key])) recipe[key] = value.recipe[key];
	if (
		value.recipe.scope === 'official' ||
		value.recipe.scope === 'full' ||
		value.recipe.scope === 'attention'
	)
		recipe.scope = value.recipe.scope;
	if (value.recipe.cache_mode === 'fused' || value.recipe.cache_mode === 'taps')
		recipe.cache_mode = value.recipe.cache_mode;
	return {
		recipe,
		datasetName: text(value.datasetName),
		purpose: value.purpose === 'position' ? 'position' : 'character',
		selectedJob: text(value.selectedJob),
		evaluationPrompt: text(value.evaluationPrompt),
		...(finite(value.evaluationSeed) ? { evaluationSeed: value.evaluationSeed } : {}),
		...(finite(value.strength) ? { strength: value.strength } : {})
	};
}
export function readImageTrainingDraft(
	storage: Pick<Storage, 'getItem'>
): ImageTrainingDraft | null {
	try {
		const value = JSON.parse(storage.getItem(IMAGE_TRAINING_DRAFT_KEY) ?? 'null');
		return value?.version === 1 ? sanitizeImageTrainingDraft(value.draft) : null;
	} catch {
		return null;
	}
}
export function writeImageTrainingDraft(
	storage: Pick<Storage, 'setItem'>,
	draft: ImageTrainingDraft
): boolean {
	try {
		const clean = sanitizeImageTrainingDraft(draft);
		if (!clean) return false;
		storage.setItem(IMAGE_TRAINING_DRAFT_KEY, JSON.stringify({ version: 1, draft: clean }));
		return true;
	} catch {
		return false;
	}
}
