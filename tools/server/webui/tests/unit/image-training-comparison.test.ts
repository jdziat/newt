import { describe, it, expect, vi, afterEach } from 'vitest';
import {
	makeComparison,
	executeComparison,
	readComparisonResponse,
	comparisonId,
	type ComparisonSettings
} from '$lib/services/image-training-comparison';
const settings: ComparisonSettings = {
	model: 'krea.gguf',
	checkpoint: 'epoch2.gguf',
	checkpointPath: '/models/epoch2.gguf',
	jobId: 'job2',
	prompt: 'subject character left of a chair',
	seed: 1234,
	strength: 0.6,
	size: '384x640',
	steps: 28,
	cfgScale: 5.5,
	negativePrompt: '',
	trainingConfig: { rank: 2 }
};
const result = { created: 42, data: [{ b64_json: 'AAAA' }] };
afterEach(() => vi.unstubAllGlobals());
describe('controlled image comparisons', () => {
	it('supports plain HTTP without randomUUID', () => {
		vi.stubGlobal('crypto', {});
		expect(comparisonId()).not.toBe(comparisonId());
	});
	it('freezes exact settings and explicitly clears base LoRA', () => {
		const s = structuredClone(settings);
		const run = makeComparison(s);
		s.trainingConfig.rank = 99;
		s.prompt = 'changed';
		expect(run.base.request.lora).toBeNull();
		expect(run.adapter.request.lora).toEqual({ name: 'epoch2.gguf', scale: 0.6 });
		const { lora: _base, ...base } = run.base.request;
		const { lora: _adapter, ...adapter } = run.adapter.request;
		expect(base).toEqual(adapter);
		expect(base.seed).toBe(1234);
		expect(run.trainingConfig.rank).toBe(2);
	});
	it('rejects implicit default guidance and random seed', () => {
		expect(() => makeComparison({ ...settings, cfgScale: 0 })).toThrow();
		expect(() => makeComparison({ ...settings, seed: -1 })).toThrow();
	});
	it('runs strictly sequentially and preserves first image when second fails', async () => {
		const calls: string[] = [];
		const saves: any[] = [];
		let release!: (v: typeof result) => void;
		const first = new Promise<typeof result>((resolve) => {
			release = resolve;
		});
		const pending = executeComparison(makeComparison(settings), {
			signal: new AbortController().signal,
			save: async (row) => {
				saves.push(row);
			},
			update: () => {},
			progress: () => {},
			render: async (request) => {
				calls.push(request.lora ? 'adapter' : 'base');
				if (request.lora) throw new Error('GPU allocation failed');
				return first;
			}
		});
		await vi.waitFor(() => expect(calls).toEqual(['base']));
		release(result);
		const record = await pending;
		expect(calls).toEqual(['base', 'adapter']);
		expect(record.status).toBe('failed');
		expect(record.base.response).toEqual(result);
		expect(record.adapter.error).toBe('GPU allocation failed');
		expect(saves.at(-1).base.response).toEqual(result);
	});
	it('does not render if provenance cannot be saved', async () => {
		const render = vi.fn();
		const record = await executeComparison(makeComparison(settings), {
			signal: new AbortController().signal,
			save: async () => {
				throw new Error('Quota exceeded');
			},
			update: () => {},
			progress: () => {},
			render
		});
		expect(render).not.toHaveBeenCalled();
		expect(record.status).toBe('failed');
	});
	it('retains SSE server error and cancels the reader', async () => {
		const cancel = vi.fn();
		const stream = new ReadableStream({
			start(c) {
				c.enqueue(new TextEncoder().encode('data: {"error":{"message":"backend aborted"}}\n\n'));
			},
			cancel
		});
		await expect(
			readComparisonResponse(
				new Response(stream, { headers: { 'content-type': 'text/event-stream' } }),
				() => {}
			)
		).rejects.toThrow('backend aborted');
		expect(cancel).toHaveBeenCalledOnce();
	});
	it('parses split frames and rejects a stream with no final image', async () => {
		const progress = vi.fn();
		const encoder = new TextEncoder();
		const stream = new ReadableStream({
			start(c) {
				c.enqueue(encoder.encode('data: {"step":1,"total_steps":2}\n\ndata: {"cre'));
				c.enqueue(encoder.encode('ated":42,"data":[{"b64_json":"AAAA"}]}\n\ndata: [DONE]\n\n'));
				c.close();
			}
		});
		expect(
			await readComparisonResponse(
				new Response(stream, { headers: { 'content-type': 'text/event-stream' } }),
				progress
			)
		).toEqual(result);
		expect(progress).toHaveBeenCalledOnce();
		await expect(
			readComparisonResponse(
				new Response('data: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } }),
				() => {}
			)
		).rejects.toThrow('without a rendered image');
	});
});
