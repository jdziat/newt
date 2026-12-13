import { describe, it, expect, vi, beforeAll, afterEach } from 'vitest';
import type { ForecastRequest } from '$lib/types/forecast';

// Mock $lib/utils BEFORE importing the service (vitest hoists vi.mock calls)
vi.mock('$lib/utils', () => ({
	getJsonHeaders: () => ({ 'Content-Type': 'application/json' })
}));

// Set up window.location for URL construction (node environment lacks window)
beforeAll(() => {
	if (typeof globalThis.window === 'undefined') {
		Object.defineProperty(globalThis, 'window', {
			value: { location: { href: 'http://localhost:8080/' } },
			writable: true
		});
	}
});

// Import after mock setup
import { ForecastService, ForecastModelsService } from '$lib/services/forecast';

const SAMPLE_REQUEST: ForecastRequest = {
	horizon: 12,
	series: [{ id: 'my-series', role: 'target', values: [1, 2, 3, 4, 5] }]
};

const SAMPLE_RESPONSE = {
	horizon: 12,
	quantile_levels: [0.1, 0.5, 0.9],
	forecasts: [
		{
			id: 'my-series',
			quantiles: {
				'0.1': Array(12).fill(0.5),
				'0.5': Array(12).fill(1.0),
				'0.9': Array(12).fill(1.5)
			},
			mean: Array(12).fill(1.0)
		}
	]
};

describe('ForecastService.forecast', () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('POSTs to /v1/forecast with correct URL, headers, and body', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve(SAMPLE_RESPONSE)
		});
		vi.stubGlobal('fetch', mockFetch);

		const result = await ForecastService.forecast(SAMPLE_REQUEST);

		expect(mockFetch).toHaveBeenCalledOnce();
		const [url, opts] = mockFetch.mock.calls[0] as [string, RequestInit & { headers: Record<string,string>, body: string }];
		expect(url).toContain('/v1/forecast');
		expect(opts.method).toBe('POST');
		expect(opts.headers['Content-Type']).toBe('application/json');
		expect(JSON.parse(opts.body)).toEqual(SAMPLE_REQUEST);
		expect(result).toEqual(SAMPLE_RESPONSE);
	});

	it('passes AbortSignal to fetch', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve(SAMPLE_RESPONSE)
		});
		vi.stubGlobal('fetch', mockFetch);

		const ctrl = new AbortController();
		await ForecastService.forecast(SAMPLE_REQUEST, ctrl.signal);

		const [, opts] = mockFetch.mock.calls[0] as [string, RequestInit];
		expect(opts.signal).toBe(ctrl.signal);
	});

	it('throws with error.message on !ok', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: false,
			status: 503,
			json: () => Promise.resolve({ error: { message: 'no model loaded' } })
		});
		vi.stubGlobal('fetch', mockFetch);

		await expect(ForecastService.forecast(SAMPLE_REQUEST)).rejects.toThrow('no model loaded');
	});

	it('falls back to status code message when error body has no message', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: false,
			status: 500,
			json: () => Promise.resolve({})
		});
		vi.stubGlobal('fetch', mockFetch);

		await expect(ForecastService.forecast(SAMPLE_REQUEST)).rejects.toThrow('500');
	});
});

describe('ForecastModelsService.getStatus', () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('GETs /v1/chronos/models/status and returns parsed JSON', async () => {
		const statusPayload = { model_loaded: true, model_path: '/models/chronos.gguf', backend: 'cpu' };
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve(statusPayload)
		});
		vi.stubGlobal('fetch', mockFetch);

		const result = await ForecastModelsService.getStatus();

		expect(mockFetch).toHaveBeenCalledOnce();
		const [url] = mockFetch.mock.calls[0] as [string];
		expect(url).toContain('/v1/chronos/models/status');
		expect(result).toEqual(statusPayload);
	});
});

describe('ForecastModelsService.load', () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('POSTs to /v1/chronos/models/load with path in body', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve({ success: true })
		});
		vi.stubGlobal('fetch', mockFetch);

		const result = await ForecastModelsService.load('/models/chronos.gguf');

		const [url, opts] = mockFetch.mock.calls[0] as [string, RequestInit & { body: string }];
		expect(url).toContain('/v1/chronos/models/load');
		expect(opts.method).toBe('POST');
		expect(JSON.parse(opts.body)).toEqual({ model: '/models/chronos.gguf' });
		expect(result).toEqual({ success: true });
	});
});
