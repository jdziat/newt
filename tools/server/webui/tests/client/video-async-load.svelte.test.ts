import { afterEach, describe, expect, it, vi } from 'vitest';
import { VideoGenerationService } from '$lib/services/video-generation';
vi.mock('$lib/utils', () => ({ getJsonHeaders: () => ({ 'Content-Type': 'application/json' }) }));
vi.mock('$lib/services/image-generation', () => ({
	errorFromResponse: async (r: Response, fallback: string) =>
		new Error((await r.json()).error?.message || fallback)
}));
const ready = {
	state: 'ready',
	model: '/models/wan.gguf',
	width: 832,
	height: 480,
	frames: { valid: [1, 5], model_type: 'Wan 2.1' }
};
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
afterEach(() => {
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
	vi.useRealTimers();
});

describe('asynchronous video model loading', () => {
	it('waits through delayed202 loading before returning the resident model', async () => {
		vi.useFakeTimers();
		const fetcher = vi
			.fn()
			.mockResolvedValueOnce(json({ state: 'loading' }, 202))
			.mockResolvedValueOnce(json({ state: 'loading' }))
			.mockResolvedValueOnce(json(ready));
		vi.stubGlobal('fetch', fetcher);
		let settled = false;
		const loading = VideoGenerationService.loadModel('wan.gguf').then((v) => {
			settled = true;
			return v;
		});
		await vi.advanceTimersByTimeAsync(0);
		expect(settled).toBe(false);
		expect(fetcher).toHaveBeenCalledTimes(2);
		await vi.advanceTimersByTimeAsync(250);
		expect(await loading).toMatchObject({
			model_loaded: true,
			model: '/models/wan.gguf',
			width: 832
		});
		expect(String(fetcher.mock.calls[1][0])).toContain('/v1/videos/models/status');
	});
	it('keeps synchronous200 server compatibility', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn().mockResolvedValue(json({ object: 'video_model', model_loaded: true }))
		);
		expect(await VideoGenerationService.loadModel('wan.gguf')).toMatchObject({
			model_loaded: true
		});
		expect(fetch).toHaveBeenCalledTimes(1);
	});
	it('surfaces an asynchronous loader failure', async () => {
		vi.stubGlobal(
			'fetch',
			vi
				.fn()
				.mockResolvedValueOnce(json({}, 202))
				.mockResolvedValueOnce(json({ state: 'failed', error: 'Missing VAE sidecar' }))
		);
		await expect(VideoGenerationService.loadModel('wan.gguf')).rejects.toThrow(
			'Missing VAE sidecar'
		);
	});
	it('does not adopt a different model loaded by another client', async () => {
		vi.stubGlobal(
			'fetch',
			vi
				.fn()
				.mockResolvedValueOnce(json({}, 202))
				.mockResolvedValueOnce(json({ ...ready, model: '/models/other.gguf' }))
		);
		await expect(VideoGenerationService.loadModel('wan.gguf')).rejects.toThrow('changed');
	});
	it('does not confuse equal filenames in different requested directories', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn().mockResolvedValueOnce(json({}, 202)).mockResolvedValueOnce(json(ready))
		);
		await expect(VideoGenerationService.loadModel('/different/wan.gguf')).rejects.toThrow(
			'changed'
		);
	});
	it('bounds repeated loading responses without claiming server cancellation', async () => {
		vi.useFakeTimers();
		const fetcher = vi
			.fn()
			.mockResolvedValueOnce(json({}, 202))
			.mockImplementation(async () => json({ state: 'loading' }));
		vi.stubGlobal('fetch', fetcher);
		const result = VideoGenerationService.loadModel('wan.gguf', { timeoutMs: 500 }).catch((e) => e);
		await vi.advanceTimersByTimeAsync(750);
		expect((await result).message).toContain('may still be loading');
		expect(fetcher.mock.calls.length).toBeLessThanOrEqual(4);
	});
	it('sends the adapter and its scale in the load request, and omits them when none', async () => {
		const fetcher = vi
			.fn()
			.mockResolvedValueOnce(json({}, 202))
			.mockResolvedValueOnce(json({ ...ready, lora: '/m/ltx.gguf', lora_scale: 0.6 }));
		vi.stubGlobal('fetch', fetcher);
		await VideoGenerationService.loadModel('wan.gguf', { lora: 'ltx.gguf', loraScale: 0.6 });
		const body = JSON.parse(String((fetcher.mock.calls[0][1] as RequestInit).body));
		expect(body).toMatchObject({ model: 'wan.gguf', lora: 'ltx.gguf', lora_scale: 0.6 });

		const bare = vi.fn().mockResolvedValueOnce(json({}, 202)).mockResolvedValueOnce(json(ready));
		vi.stubGlobal('fetch', bare);
		await VideoGenerationService.loadModel('wan.gguf');
		const bareBody = JSON.parse(String((bare.mock.calls[0][1] as RequestInit).body));
		expect(bareBody).not.toHaveProperty('lora');
		expect(bareBody).not.toHaveProperty('lora_scale');
	});
	it('surfaces status HTTP errors', async () => {
		vi.stubGlobal(
			'fetch',
			vi
				.fn()
				.mockResolvedValueOnce(json({}, 202))
				.mockResolvedValueOnce(json({ error: { message: 'Status unavailable' } }, 503))
		);
		await expect(VideoGenerationService.loadModel('wan.gguf')).rejects.toThrow(
			'Status unavailable'
		);
	});
});
