import { describe, it, expect, vi, afterEach } from 'vitest';
import { CollectionsService, CollectionsHttpError } from '$lib/services/collections';
import type { CollectionJobEvent } from '$lib/types/collections';

// ── Helpers ───────────────────────────────────────────────────────────────────

/** Build a Response whose body streams the given string chunks then closes. */
function streamResponse(
	chunks: string[],
	init: { status?: number; statusText?: string } = {}
): Response {
	const encoder = new TextEncoder();
	const body = new ReadableStream<Uint8Array>({
		start(controller) {
			for (const c of chunks) controller.enqueue(encoder.encode(c));
			controller.close();
		}
	});
	return new Response(body, {
		status: init.status ?? 200,
		statusText: init.statusText ?? 'OK'
	});
}

/** Run streamJobEvents to completion (resolves when onDone or onError fires). */
function runStream(
	onEvent: (e: CollectionJobEvent) => void,
	opts: { onError?: (e: Error) => void; timeoutMs?: number } = {}
): Promise<{ done: boolean; error: Error | null }> {
	return new Promise((resolve) => {
		let settled = false;
		const settle = (done: boolean, error: Error | null) => {
			if (settled) return;
			settled = true;
			resolve({ done, error });
		};
		CollectionsService.streamJobEvents(
			'col-1',
			'job-1',
			onEvent,
			(err) => {
				opts.onError?.(err);
				settle(false, err);
			},
			() => settle(true, null)
		);
		// Safety timeout so an abort case (no callback fires) still resolves.
		setTimeout(() => settle(false, null), opts.timeoutMs ?? 300);
	});
}

afterEach(() => {
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
});

// ── Tests ─────────────────────────────────────────────────────────────────────

describe('CollectionsService.streamJobEvents', () => {
	it('parses a frame split across chunk boundaries mid-`data:` line', async () => {
		vi.stubGlobal(
			'fetch',
			vi
				.fn()
				.mockResolvedValue(
					streamResponse(['data: {"type":"job_st', 'art","total_epochs":3}\n', 'data: [DONE]\n'])
				)
		);

		const events: CollectionJobEvent[] = [];
		const { done } = await runStream((e) => events.push(e));

		expect(events).toEqual([{ type: 'job_start', total_epochs: 3 }]);
		expect(done).toBe(true);
	});

	it('fires onDone on the `[DONE]` sentinel and does not emit it as an event', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn().mockResolvedValue(streamResponse(['data: {"type":"cancelled"}\n', 'data: [DONE]\n']))
		);

		const events: CollectionJobEvent[] = [];
		const { done } = await runStream((e) => events.push(e));

		expect(events).toEqual([{ type: 'cancelled' }]);
		expect(done).toBe(true);
	});

	it('fires onDone on a clean EOF (stream closes without `[DONE]`)', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn().mockResolvedValue(streamResponse(['data: {"type":"job_start","total_epochs":1}\n']))
		);

		const events: CollectionJobEvent[] = [];
		const { done } = await runStream((e) => events.push(e));

		expect(events).toHaveLength(1);
		expect(done).toBe(true);
	});

	it('does NOT call onError or onDone when the fetch is aborted', async () => {
		const abortErr = new DOMException('The operation was aborted.', 'AbortError');
		vi.stubGlobal('fetch', vi.fn().mockRejectedValue(abortErr));

		const onError = vi.fn();
		const onDone = vi.fn();
		CollectionsService.streamJobEvents('c', 'j', () => {}, onError, onDone);
		await new Promise((r) => setTimeout(r, 30));

		expect(onError).not.toHaveBeenCalled();
		expect(onDone).not.toHaveBeenCalled();
	});

	it('calls onError with a 404 CollectionsHttpError on a non-ok response', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn().mockResolvedValue(new Response(null, { status: 404, statusText: 'Not Found' }))
		);

		let captured: Error | null = null;
		await runStream(() => {}, { onError: (e) => (captured = e) });

		expect(captured).toBeInstanceOf(CollectionsHttpError);
		expect((captured as unknown as CollectionsHttpError).status).toBe(404);
	});

	it('encodeURIComponent-escapes the collection and job path segments', async () => {
		const fetchMock = vi.fn().mockResolvedValue(streamResponse(['data: [DONE]\n']));
		vi.stubGlobal('fetch', fetchMock);

		await new Promise<void>((resolve) => {
			CollectionsService.streamJobEvents(
				'c/1',
				'j 2',
				() => {},
				undefined,
				() => resolve()
			);
		});

		const url = String(fetchMock.mock.calls[0][0]);
		expect(url).toContain('/c%2F1/jobs/j%202/events');
	});
});
