import type { ImageGenerationRequest, ImageGenerationResponse, ImageSSEEvent } from '$lib/types';
import { localId } from '$lib/utils/local-id';

export type ComparisonRequest = Omit<ImageGenerationRequest, 'lora'> & {
	lora: { name: string; scale: number } | null;
};
export interface ComparisonSettings {
	model: string;
	checkpoint: string;
	checkpointPath: string;
	jobId: string;
	prompt: string;
	seed: number;
	strength: number;
	size: string;
	steps: number;
	cfgScale: number;
	negativePrompt: string;
	trainingConfig: Record<string, unknown>;
}
export interface ComparisonArm {
	request: ComparisonRequest;
	response?: ImageGenerationResponse;
	error?: string;
}
export interface ImageTrainingComparisonRecord {
	id: string;
	created: number;
	jobId: string;
	checkpointPath: string;
	trainingConfig: Record<string, unknown>;
	status:
		| 'pending'
		| 'rendering_base'
		| 'rendering_adapter'
		| 'completed'
		| 'failed'
		| 'interrupted';
	base: ComparisonArm;
	adapter: ComparisonArm;
	error?: string;
}
export function comparisonId(): string {
	// See $lib/utils/local-id: plain-HTTP LAN origins have no crypto.randomUUID.
	return localId('comparison');
}
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v));
export function makeComparison(settings: ComparisonSettings): ImageTrainingComparisonRecord {
	if (!settings.model || !settings.checkpoint || !settings.prompt.trim())
		throw new Error('Select a checkpoint and enter an evaluation prompt.');
	if (!Number.isSafeInteger(settings.seed) || settings.seed < 0 || settings.seed > 2147483647)
		throw new Error('Use a fixed nonnegative seed for comparison.');
	if (!Number.isFinite(settings.strength) || settings.strength < 0 || settings.strength > 2)
		throw new Error('Adapter strength must be between 0 and 2.');
	if (
		!Number.isSafeInteger(settings.steps) ||
		settings.steps < 1 ||
		settings.steps > 150 ||
		!Number.isFinite(settings.cfgScale) ||
		settings.cfgScale <= 0 ||
		settings.cfgScale > 30
	)
		throw new Error('Check comparison steps and guidance values.');
	const match = /^(\d+)x(\d+)$/.exec(settings.size);
	if (
		!match ||
		match.slice(1).some((n) => Number(n) < 64 || Number(n) > 4096 || Number(n) % 8 !== 0)
	)
		throw new Error('Comparison size must use width×height multiples of 8 between 64 and 4096.');
	const request: ComparisonRequest = {
		model: settings.model,
		prompt: settings.prompt,
		negative_prompt: settings.negativePrompt,
		seed: settings.seed,
		size: settings.size,
		steps: settings.steps,
		cfg_scale: settings.cfgScale,
		n: 1,
		stream: true,
		response_format: 'b64_json',
		lora: null
	};
	return {
		id: comparisonId(),
		created: Date.now(),
		jobId: settings.jobId,
		checkpointPath: settings.checkpointPath,
		trainingConfig: clone(settings.trainingConfig),
		status: 'pending',
		base: { request: clone(request) },
		adapter: {
			request: { ...clone(request), lora: { name: settings.checkpoint, scale: settings.strength } }
		}
	};
}
export function comparisonImages(arm: ComparisonArm): string[] {
	return (
		arm.response?.data
			?.map((item) => item.b64_json)
			.filter((value): value is string => typeof value === 'string' && value.length > 0) ?? []
	);
}
/** A partial result is retained; the second request never starts after a failed first arm. */
export async function executeComparison(
	initial: ImageTrainingComparisonRecord,
	options: {
		signal: AbortSignal;
		render(
			request: ComparisonRequest,
			signal: AbortSignal,
			onProgress: (event: ImageSSEEvent) => void
		): Promise<ImageGenerationResponse>;
		save(record: ImageTrainingComparisonRecord): Promise<void>;
		update(record: ImageTrainingComparisonRecord): void;
		progress(arm: 'base' | 'adapter', event: ImageSSEEvent): void;
	}
): Promise<ImageTrainingComparisonRecord> {
	const record = clone(initial);
	const publish = async () => {
		options.update(clone(record));
		await options.save(clone(record));
	};
	let arm: 'base' | 'adapter' = 'base';
	try {
		await publish();
		for (arm of ['base', 'adapter'] as const) {
			options.signal.throwIfAborted();
			record.status = arm === 'base' ? 'rendering_base' : 'rendering_adapter';
			await publish();
			const response = await options.render(clone(record[arm].request), options.signal, (event) =>
				options.progress(arm, event)
			);
			record[arm].response = response;
			options.signal.throwIfAborted();
			if (!comparisonImages(record[arm]).length)
				throw new Error('The server returned no rendered image.');
			await publish();
		}
		record.status = 'completed';
		await publish();
	} catch (error) {
		record.status = options.signal.aborted ? 'interrupted' : 'failed';
		record.error = error instanceof Error ? error.message : String(error);
		record[arm].error = record.error;
		options.update(clone(record));
		try {
			await options.save(clone(record));
		} catch {
			/* caller exposes storage failure; retain visible pixels */
		}
	}
	return record;
}
/** Parse image SSE while retaining server errors rather than treating them as empty success. */
export async function readComparisonResponse(
	response: Response,
	onProgress: (event: ImageSSEEvent) => void
): Promise<ImageGenerationResponse> {
	if (!response.ok) {
		let message = `Generation failed: HTTP ${response.status}`;
		try {
			const data = await response.json();
			message = data.error?.message ?? data.message ?? message;
		} catch {
			/* retain HTTP */
		}
		throw new Error(message);
	}
	if (!response.headers.get('content-type')?.includes('text/event-stream')) return response.json();
	if (!response.body) throw new Error('No generation response body.');
	let result: ImageGenerationResponse | null = null;
	let buffer = '';
	const decoder = new TextDecoder();
	const reader = response.body.getReader();
	const line = (raw: string) => {
		if (!raw.startsWith('data:')) return;
		const text = raw.slice(5).trim();
		if (!text || text === '[DONE]') return;
		let event;
		try {
			event = JSON.parse(text);
		} catch {
			return;
		}
		if (event.error)
			throw new Error(
				typeof event.error === 'string'
					? event.error
					: (event.error.message ?? 'Generation failed.')
			);
		if (event.data) result = event;
		else if (Number.isFinite(event.step)) onProgress(event);
	};
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			buffer += decoder.decode(value, { stream: true });
			const lines = buffer.split('\n');
			buffer = lines.pop() ?? '';
			for (const entry of lines) line(entry);
		}
		if (buffer) line(buffer);
	} catch (error) {
		await reader.cancel().catch(() => {});
		throw error;
	} finally {
		reader.releaseLock();
	}
	if (!result) throw new Error('Generation ended without a rendered image.');
	return result;
}
