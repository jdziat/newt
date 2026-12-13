import { describe, it, expect, vi, beforeAll, afterEach } from 'vitest';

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
import { CollectionsService, CollectionsHttpError } from '$lib/services/collections';

const COLLECTION_ID = 'col-abc123';
const JOB_ID = 'job-xyz789';

const SAMPLE_COLLECTION = {
	id: COLLECTION_ID,
	name: 'Test Collection',
	base_model: 'chronos-2-small',
	created_at: 1720000000
};

const SAMPLE_DATASET = {
	id: 'ds-aaa111',
	collection_id: COLLECTION_ID,
	n_series: 10,
	n_points: 1000,
	stats: {
		n_series: 10,
		n_points: 1000,
		n_null: 0,
		length_min: 90,
		length_max: 110,
		length_mean: 100,
		min: 0.0,
		max: 1.0
	},
	created_at: 1720000001
};

const SAMPLE_JOB = {
	job_id: JOB_ID,
	collection_id: COLLECTION_ID,
	job_kind: 'chronos' as const,
	status: 'running' as const
};

describe('CollectionsService.createCollection', () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('POSTs to /v1/collections with {name} body', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve({ collection_id: COLLECTION_ID })
		});
		vi.stubGlobal('fetch', mockFetch);

		const result = await CollectionsService.createCollection('Test Collection');

		expect(mockFetch).toHaveBeenCalledOnce();
		const [url, opts] = mockFetch.mock.calls[0] as [
			string,
			RequestInit & { headers: Record<string, string>; body: string }
		];
		expect(url).toContain('/v1/collections');
		expect(opts.method).toBe('POST');
		expect(opts.headers['Content-Type']).toBe('application/json');
		expect(JSON.parse(opts.body)).toEqual({ name: 'Test Collection' });
		expect(result).toEqual({ collection_id: COLLECTION_ID });
	});

	it('POSTs with base_model when provided', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve({ collection_id: COLLECTION_ID })
		});
		vi.stubGlobal('fetch', mockFetch);

		await CollectionsService.createCollection('Test Collection', 'chronos-2-small');

		const [, opts] = mockFetch.mock.calls[0] as [string, RequestInit & { body: string }];
		expect(JSON.parse(opts.body)).toEqual({
			name: 'Test Collection',
			base_model: 'chronos-2-small'
		});
	});

	it('throws CollectionsHttpError with status on non-2xx', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: false,
			status: 400,
			json: () => Promise.resolve({ error: { message: 'Invalid name' } })
		});
		vi.stubGlobal('fetch', mockFetch);

		await expect(CollectionsService.createCollection('')).rejects.toThrow(CollectionsHttpError);
		try {
			await CollectionsService.createCollection('');
		} catch (err) {
			expect(err).toBeInstanceOf(CollectionsHttpError);
			expect((err as CollectionsHttpError).status).toBe(400);
		}
	});
});

describe('CollectionsService.listCollections', () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('GETs /v1/collections and returns parsed JSON array', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve([SAMPLE_COLLECTION])
		});
		vi.stubGlobal('fetch', mockFetch);

		const result = await CollectionsService.listCollections();

		expect(mockFetch).toHaveBeenCalledOnce();
		const [url, opts] = mockFetch.mock.calls[0] as [
			string,
			RequestInit & { headers: Record<string, string> }
		];
		expect(url).toContain('/v1/collections');
		expect(opts?.method ?? 'GET').toBe('GET');
		expect(result).toEqual([SAMPLE_COLLECTION]);
	});

	it('throws CollectionsHttpError on non-2xx', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: false,
			status: 500,
			json: () => Promise.resolve({})
		});
		vi.stubGlobal('fetch', mockFetch);

		await expect(CollectionsService.listCollections()).rejects.toThrow(CollectionsHttpError);
	});
});

describe('CollectionsService.uploadDataset', () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('POSTs raw JSONL text to /v1/collections/:id/datasets', async () => {
		const jsonlText = '{"id":"s1","values":[1,2,3]}\n{"id":"s2","values":[4,5,6]}\n';
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve(SAMPLE_DATASET)
		});
		vi.stubGlobal('fetch', mockFetch);

		const result = await CollectionsService.uploadDataset(COLLECTION_ID, jsonlText);

		expect(mockFetch).toHaveBeenCalledOnce();
		const [url, opts] = mockFetch.mock.calls[0] as [string, RequestInit & { body: string }];
		expect(url).toContain(`/v1/collections/${COLLECTION_ID}/datasets`);
		expect(opts.method).toBe('POST');
		expect(opts.body).toBe(jsonlText);
		expect(result).toEqual(SAMPLE_DATASET);
	});
});

describe('CollectionsService.train', () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('POSTs train body including cross_learning to /v1/collections/:id/train', async () => {
		const trainBody = {
			context_length: 512,
			horizon: 24,
			epochs: 5,
			cross_learning: true,
			dataset_ids: ['ds-aaa111']
		};
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve({ job_id: JOB_ID })
		});
		vi.stubGlobal('fetch', mockFetch);

		const result = await CollectionsService.train(COLLECTION_ID, trainBody);

		expect(mockFetch).toHaveBeenCalledOnce();
		const [url, opts] = mockFetch.mock.calls[0] as [
			string,
			RequestInit & { headers: Record<string, string>; body: string }
		];
		expect(url).toContain(`/v1/collections/${COLLECTION_ID}/train`);
		expect(opts.method).toBe('POST');
		expect(opts.headers['Content-Type']).toBe('application/json');
		const parsedBody = JSON.parse(opts.body);
		expect(parsedBody.cross_learning).toBe(true);
		expect(parsedBody.dataset_ids).toEqual(['ds-aaa111']);
		expect(result).toEqual({ job_id: JOB_ID });
	});

	it('throws CollectionsHttpError carrying status on non-2xx', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: false,
			status: 503,
			json: () => Promise.resolve({ error: { message: 'No model available' } })
		});
		vi.stubGlobal('fetch', mockFetch);

		let caughtErr: unknown;
		try {
			await CollectionsService.train(COLLECTION_ID, {});
		} catch (err) {
			caughtErr = err;
		}
		expect(caughtErr).toBeInstanceOf(CollectionsHttpError);
		expect((caughtErr as CollectionsHttpError).status).toBe(503);
		expect((caughtErr as CollectionsHttpError).message).toContain('No model available');
	});
});

describe('CollectionsService.getJob', () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it('GETs /v1/collections/:id/jobs/:jid', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: true,
			json: () => Promise.resolve(SAMPLE_JOB)
		});
		vi.stubGlobal('fetch', mockFetch);

		const result = await CollectionsService.getJob(COLLECTION_ID, JOB_ID);

		const [url] = mockFetch.mock.calls[0] as [string];
		expect(url).toContain(`/v1/collections/${COLLECTION_ID}/jobs/${JOB_ID}`);
		expect(result).toEqual(SAMPLE_JOB);
	});
});

describe('CollectionsHttpError', () => {
	it('carries status code', () => {
		const err = new CollectionsHttpError('Not found', 404);
		expect(err).toBeInstanceOf(Error);
		expect(err).toBeInstanceOf(CollectionsHttpError);
		expect(err.status).toBe(404);
		expect(err.message).toBe('Not found');
		expect(err.name).toBe('CollectionsHttpError');
	});

	it('falls back to status code message when error body has no message', async () => {
		const mockFetch = vi.fn().mockResolvedValue({
			ok: false,
			status: 404,
			json: () => Promise.resolve({})
		});
		vi.stubGlobal('fetch', mockFetch);

		let caughtErr: unknown;
		try {
			await CollectionsService.getCollection(COLLECTION_ID);
		} catch (err) {
			caughtErr = err;
		}
		expect((caughtErr as CollectionsHttpError).message).toContain('404');
	});
});
