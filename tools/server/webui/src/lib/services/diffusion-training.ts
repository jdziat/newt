export interface ImageTrainingBatch {
	id: string;
	name: string;
	count: number;
	ready: boolean;
	resolution_default: number;
	caption_dropout_default: number;
	dimensions?: { width: number; height: number; count: number }[];
}
export interface ImageTrainingTelemetry {
	step: number;
	grad_norm: number;
	clip_coef: number;
	clipped_steps: number;
}

/** Poll snapshots and SSE replay can arrive in either order. Never move a sample backwards. */
export function latestTrainingTelemetry(
	current: ImageTrainingTelemetry | null,
	incoming: ImageTrainingTelemetry | null | undefined
): ImageTrainingTelemetry | null {
	if (
		!incoming ||
		!Number.isSafeInteger(incoming.step) ||
		incoming.step < 1 ||
		!Number.isFinite(incoming.grad_norm) ||
		incoming.grad_norm < 0 ||
		!Number.isFinite(incoming.clip_coef) ||
		incoming.clip_coef < 0 ||
		incoming.clip_coef > 1 ||
		!Number.isSafeInteger(incoming.clipped_steps) ||
		incoming.clipped_steps < 0
	)
		return current;
	return !current || incoming.step > current.step ? incoming : current;
}

export interface ImageTrainingJob {
	id: string;
	batch: string;
	base_model: string;
	output_name: string;
	status: string;
	step: number;
	total_steps: number;
	epoch: number;
	total_epochs: number;
	last_loss: number;
	last_lr: number;
	telemetry?: ImageTrainingTelemetry;
	eta_seconds: number;
	error?: string;
	output?: string;
	checkpoints: string[];
	config: Record<string, unknown>;
	preprocess?: { done: number; total: number };
}
export interface ImageTrainingRecipe {
	batch: string;
	base_model: string;
	output_name: string;
	steps: number;
	rank: number;
	alpha: number;
	learning_rate: number;
	batch_size: number;
	resolution: number;
	seed: number;
	caption_dropout: number;
	checkpoint_every_epochs: number;
	checkpoint_keep: number;
	warmup_steps?: number;
	scope: 'official' | 'full' | 'attention';
	cache_mode: 'fused' | 'taps';
}
export const trainingTerminal = (status: string) =>
	['completed', 'failed', 'cancelled'].includes(status);
const BASE = '/v1/diffusion/training';
async function request<T>(path: string, body?: unknown): Promise<T> {
	const response = await fetch(
		BASE + path,
		body === undefined
			? undefined
			: {
					method: 'POST',
					headers: { 'Content-Type': 'application/json' },
					body: JSON.stringify(body)
				}
	);
	if (!response.ok) {
		let message = response.statusText;
		try {
			const data = await response.json();
			message = data.error?.message ?? data.message ?? message;
		} catch {
			/* retain HTTP error */
		}
		throw new Error(message || `HTTP ${response.status}`);
	}
	return response.json();
}
export const diffusionTraining = {
	batches: () => request<{ batches: ImageTrainingBatch[] }>('/batches'),
	batch: (id: string) => request<ImageTrainingBatch>(`/batches/${encodeURIComponent(id)}`),
	createBatch: (name: string) => request<{ id: string }>('/batches', { name }),
	append: (id: string, items: { image: string; caption: string }[]) =>
		request<{ count: number; warnings: string[] }>(`/batches/${encodeURIComponent(id)}/items`, {
			items
		}),
	jobs: () => request<{ jobs: ImageTrainingJob[] }>('/jobs'),
	job: (id: string) => request<ImageTrainingJob>(`/jobs/${encodeURIComponent(id)}`),
	launch: (recipe: ImageTrainingRecipe) => request<{ id: string; status: string }>('/jobs', recipe),
	preprocess: (recipe: ImageTrainingRecipe) =>
		request<Record<string, unknown>>('/jobs', {
			batch: recipe.batch,
			dry_run: true,
			resolution: recipe.resolution,
			seed: recipe.seed,
			cache_mode: recipe.cache_mode
		}),
	cancel: (id: string) => request<unknown>(`/jobs/${encodeURIComponent(id)}/cancel`, {})
};
export const EVALUATION_KEY = 'llama:image-training-evaluation';
export interface ImageTrainingEvaluation {
	model: string;
	adapter: string;
	prompt: string;
	seed: number;
	strength: number;
}
export function readEvaluation(raw: string | null): ImageTrainingEvaluation | null {
	try {
		const value = JSON.parse(raw ?? 'null');
		return value &&
			typeof value.model === 'string' &&
			typeof value.adapter === 'string' &&
			typeof value.prompt === 'string' &&
			Number.isSafeInteger(value.seed) &&
			value.seed >= 0 &&
			Number.isFinite(value.strength) &&
			value.strength >= 0 &&
			value.strength <= 2
			? value
			: null;
	} catch {
		return null;
	}
}

/** Telemetry supplements polling; losing the stream never changes job status. */
export async function watchTrainingSteps(
	id: string,
	signal: AbortSignal,
	onStep: (value: ImageTrainingTelemetry) => void
): Promise<void> {
	const response = await fetch(`${BASE}/jobs/${encodeURIComponent(id)}/events`, { signal });
	if (!response.ok || !response.body) return;
	const reader = response.body.getReader();
	const decoder = new TextDecoder();
	let buffer = '';
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			buffer += decoder.decode(value, { stream: true });
			const lines = buffer.split('\n');
			buffer = lines.pop() ?? '';
			for (const line of lines) {
				if (!line.startsWith('data:')) continue;
				const data = line.slice(5).trim();
				if (data === '[DONE]') return;
				try {
					const event = JSON.parse(data);
					if (event.type === 'step' && latestTrainingTelemetry(null, event)) onStep(event);
				} catch {
					/* Ignore malformed telemetry */
				}
			}
		}
	} finally {
		reader.releaseLock();
	}
}

/** Jobs record an absolute path; selectors use registry ids. Never match filenames alone. */
export function resolveTrainingModel<T extends { id: string; path: string }>(
	models: T[],
	model: string
): T | undefined {
	return models.find((row) => row.id === model || row.path === model);
}

/** Generation merges adapters into resident weights even when its base-model id stays the same. */
export async function prepareTrainingBase(
	model: string,
	store: {
		loadedImageModel: { id: string } | null;
		modelLoading: boolean;
		error: string | null;
		loadModel(id: string): Promise<void>;
		fetchModels(): Promise<void>;
	},
	unloadLora: () => Promise<{ success: boolean; error?: string }>
): Promise<void> {
	if (store.modelLoading)
		throw new Error('A model is loading. Wait for it to finish before starting training.');
	if (store.loadedImageModel?.id !== model) {
		await store.loadModel(model);
		if (store.error) throw new Error(store.error);
	}
	// The server makes this a no-op when no adapter is merged. Calling it even
	// for an unchanged model also handles generation performed in another tab.
	const result = await unloadLora();
	if (!result.success)
		throw new Error(result.error || 'Unable to clear the resident LoRA before training.');
	await store.fetchModels();
	if (store.error) throw new Error(store.error);
	if (store.loadedImageModel?.id !== model)
		throw new Error(
			'The selected base model is no longer loaded. Select it again before training.'
		);
}
