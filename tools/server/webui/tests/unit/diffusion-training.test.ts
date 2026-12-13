import { describe, it, expect, vi, afterEach } from 'vitest';
import {
	diffusionTraining,
	trainingTerminal,
	readEvaluation,
	watchTrainingSteps,
	latestTrainingTelemetry,
	prepareTrainingBase,
	resolveTrainingModel
} from '$lib/services/diffusion-training';
afterEach(() => vi.unstubAllGlobals());
describe('Image training contracts', () => {
	it('preserves actionable server errors', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn().mockResolvedValue(
				new Response(JSON.stringify({ error: { message: 'GPU held by job_42' } }), {
					status: 409
				})
			)
		);
		await expect(diffusionTraining.cancel('job_1')).rejects.toThrow('GPU held by job_42');
	});
	it('encodes the job id', async () => {
		const fetch = vi.fn().mockResolvedValue(new Response('{}'));
		vi.stubGlobal('fetch', fetch);
		await diffusionTraining.job('a/b');
		expect(fetch.mock.calls[0][0]).toBe('/v1/diffusion/training/jobs/a%2Fb');
	});
	it('does not treat preparation or lost connection as completed', () => {
		for (const state of ['pending', 'preprocessing', 'training', 'unknown'])
			expect(trainingTerminal(state)).toBe(false);
		for (const state of ['completed', 'failed', 'cancelled'])
			expect(trainingTerminal(state)).toBe(true);
	});
	it('validates evaluation settings and preserves explicit zero strength', () => {
		const evaluation = {
			model: 'krea',
			adapter: '/saved.gguf',
			prompt: 'left of the tree',
			seed: 42,
			strength: 0
		};
		expect(readEvaluation(JSON.stringify(evaluation))).toEqual(evaluation);
		expect(readEvaluation(JSON.stringify({ ...evaluation, seed: -1 }))).toBeNull();
		expect(readEvaluation(JSON.stringify({ ...evaluation, strength: 3 }))).toBeNull();
		expect(readEvaluation('{')).toBeNull();
	});
	it('keeps the latest sample across polling, replay, and missing historical telemetry', () => {
		const final = { step: 1200, grad_norm: 9, clip_coef: 0.1, clipped_steps: 30 };
		const replay = { step: 1000, grad_norm: 2, clip_coef: 0.5, clipped_steps: 3 };
		expect(latestTrainingTelemetry(final, replay)).toEqual(final);
		expect(latestTrainingTelemetry(replay, final)).toEqual(final);
		expect(latestTrainingTelemetry(final, undefined)).toEqual(final);
		expect(latestTrainingTelemetry(null, undefined)).toBeNull();
		expect(latestTrainingTelemetry(final, { ...final, grad_norm: 1 })).toEqual(final);
		for (const invalid of [
			{ ...final, step: 0 },
			{ ...final, grad_norm: NaN },
			{ ...final, grad_norm: -1 },
			{ ...final, clip_coef: Infinity },
			{ ...final, clip_coef: -0.1 },
			{ ...final, clip_coef: 1.1 },
			{ ...final, clipped_steps: -1 }
		])
			expect(latestTrainingTelemetry(null, invalid)).toBeNull();
	});
	it('reads fragmented telemetry', async () => {
		const encoder = new TextEncoder();
		const step = JSON.stringify({
			type: 'step',
			step: 4,
			grad_norm: 2,
			clip_coef: 0.5,
			clipped_steps: 3
		});
		const stream = new ReadableStream({
			start(c) {
				c.enqueue(encoder.encode('data: ' + step.slice(0, 20)));
				c.enqueue(encoder.encode(step.slice(20) + '\n\ndata: [DONE]\n\n'));
				c.close();
			}
		});
		vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(stream)));
		const receive = vi.fn();
		await watchTrainingSteps('job', new AbortController().signal, receive);
		expect(receive).toHaveBeenCalledOnce();
		expect(receive.mock.calls[0][0].clipped_steps).toBe(3);
	});
});

describe('Training after adapter evaluation', () => {
	function store(id: string) {
		return {
			loadedImageModel: { id },
			modelLoading: false,
			error: null as string | null,
			loadModel: vi.fn(async (_id: string) => {}),
			fetchModels: vi.fn(async () => {})
		};
	}
	it('clears merged weights even when the base model id is unchanged', async () => {
		const state = store('krea2.gguf');
		const unload = vi.fn(async () => ({ success: true }));
		await prepareTrainingBase('krea2.gguf', state, unload);
		expect(state.loadModel).not.toHaveBeenCalled();
		expect(unload).toHaveBeenCalledOnce();
		expect(state.fetchModels).toHaveBeenCalledOnce();
	});
	it('loads the explicit selection before clearing its adapter', async () => {
		const state = store('previous.gguf');
		const calls: string[] = [];
		state.loadModel.mockImplementation(async (id) => {
			calls.push(id);
			state.loadedImageModel = { id };
		});
		await prepareTrainingBase('chosen.gguf', state, async () => {
			calls.push('unload');
			return { success: true };
		});
		expect(calls).toEqual(['chosen.gguf', 'unload']);
	});
	it('propagates cleanup errors so launch cannot proceed', async () => {
		const state = store('krea2.gguf');
		const launch = vi.fn();
		await expect(
			(async () => {
				await prepareTrainingBase('krea2.gguf', state, async () => {
					throw new Error('GPU busy');
				});
				launch();
			})()
		).rejects.toThrow('GPU busy');
		expect(launch).not.toHaveBeenCalled();
	});
	it('resolves an absolute job model path without guessing from a filename', () => {
		const model = { id: 'krea2-base-q8_0.gguf', path: '/home/models/krea2-base-q8_0.gguf' };
		expect(resolveTrainingModel([model], model.path)).toBe(model);
		expect(resolveTrainingModel([model], model.id)).toBe(model);
		expect(resolveTrainingModel([model], '/other/krea2-base-q8_0.gguf')).toBeUndefined();
	});
});
