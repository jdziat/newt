import type { TrainingJobParams } from '$lib/types/training';

export const TEXT_TRAINING_DRAFT_KEY = 'llama:text-training-draft:v1';
export function emptyTextTrainingDraft() {
	return {
		model: '',
		dataMode: 'path' as 'path' | 'text',
		dataPath: '',
		dataText: '',
		epochs: 1,
		learningRate: 1e-5,
		optimizer: 'adamw' as TrainingJobParams['optimizer'],
		batchSize: 1,
		contextLength: 512,
		useLora: true,
		loraRank: 16,
		loraAlpha: 32,
		autoLr: false,
		showAdvanced: false,
		validationSplit: 0.05,
		weightDecay: 0.01,
		gradientCheckpointing: true,
		warmupSteps: 10,
		earlyStoppingPatience: 0,
		maxGradNorm: 1,
		chunkTokens: 0,
		ubatchSize: 0,
		flashAttnValue: '-1',
		packing: false,
		stride: 0,
		savePath: '',
		lrMin: 0,
		lrDecayEpochs: 0,
		repeatedParams: {} as Partial<TrainingJobParams>
	};
}
export type TextTrainingDraft = ReturnType<typeof emptyTextTrainingDraft>;
const record = (value: unknown): value is Record<string, unknown> =>
	!!value && typeof value === 'object' && !Array.isArray(value);
const optionalNumbers = [
	'chunk_tokens',
	'ubatch_size',
	'flash_attn',
	'stride',
	'lr_min',
	'lr_decay_epochs'
] as const;
/** Allowlist form values only: no browser File objects, blobs, job state, or arbitrary metadata. */
export function sanitizeTextTrainingDraft(value: unknown): TextTrainingDraft | null {
	if (!record(value)) return null;
	const draft = emptyTextTrainingDraft();
	for (const key of Object.keys(draft) as (keyof TextTrainingDraft)[]) {
		if (key === 'repeatedParams') continue;
		const v = value[key];
		const fallback = draft[key];
		if (typeof v === typeof fallback && (typeof v !== 'number' || Number.isFinite(v)))
			(draft as Record<string, unknown>)[key] = v;
	}
	if (!['path', 'text'].includes(draft.dataMode)) draft.dataMode = 'path';
	if (!['adam', 'adamw', 'sgd'].includes(draft.optimizer)) draft.optimizer = 'adamw';
	if (!['-1', '0', '1'].includes(draft.flashAttnValue)) draft.flashAttnValue = '-1';
	// Preserve explicit optional zero/false parameters from Repeat Last without
	// storing another copy of the prior job's source text or unrelated fields.
	if (record(value.repeatedParams)) {
		for (const key of optionalNumbers) {
			const v = value.repeatedParams[key];
			if (typeof v === 'number' && Number.isFinite(v)) draft.repeatedParams[key] = v;
		}
		if (typeof value.repeatedParams.packing === 'boolean')
			draft.repeatedParams.packing = value.repeatedParams.packing;
		if (typeof value.repeatedParams.save_path === 'string')
			draft.repeatedParams.save_path = value.repeatedParams.save_path;
	}
	return draft;
}
export function readTextTrainingDraft(storage: Pick<Storage, 'getItem'>): TextTrainingDraft | null {
	try {
		const saved = JSON.parse(storage.getItem(TEXT_TRAINING_DRAFT_KEY) ?? 'null');
		return saved?.version === 1 ? sanitizeTextTrainingDraft(saved.draft) : null;
	} catch {
		return null;
	}
}
export function writeTextTrainingDraft(
	storage: Pick<Storage, 'setItem'>,
	draft: TextTrainingDraft
): boolean {
	try {
		const clean = sanitizeTextTrainingDraft(draft);
		if (!clean) return false;
		storage.setItem(TEXT_TRAINING_DRAFT_KEY, JSON.stringify({ version: 1, draft: clean }));
		return true;
	} catch {
		return false;
	}
}
