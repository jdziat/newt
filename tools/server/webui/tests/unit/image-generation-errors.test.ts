import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { ImageGenerationService, errorFromResponse } from '$lib/services/image-generation';

// ---------------------------------------------------------------------------
// P0-4 -- EVERY IMAGE-PATH ERROR WAS SILENT.
//
// `ImageGenerationService.generate` used to throw only when
// `!response.ok && !params.stream`. The UI always sends `stream: true`, so the
// throw was dead code: a 400, 500 or 503 was returned as an ordinary Response,
// handed to `handleSSEStream`, read as if the JSON error body were an SSE
// stream, matched no `data: ` line, and returned null having called nothing.
// `onError` never fired and the store's `error` was never set, so the page
// showed the empty state plus a frozen `0% Step 0/0` -- indistinguishable from
// "still rendering".
//
// The functional audit measured this against three realistic bodies and found
// NOTHING on the page in all three cases; those exact three are the table below.
// Every assertion here is on the SERVER'S OWN STRING, because a generic
// "Generation failed" in its place is the same defect with a different symptom:
// the server's messages name the dimension, the ring reset, the busy pipeline.
// ---------------------------------------------------------------------------

const AUDIT_CASES = [
	{ status: 400, message: 'Image dimensions 99999x99999 exceed the maximum supported size' },
	{ status: 500, message: 'GPU ring reset detected during render; result discarded' },
	{ status: 503, message: 'Generation already in progress' }
] as const;

function errorResponse(status: number, message: string): Response {
	return new Response(
		JSON.stringify({ error: { message, type: 'invalid_request_error', code: status } }),
		{ status, headers: { 'Content-Type': 'application/json' } }
	);
}

const originalFetch = globalThis.fetch;

beforeEach(() => {
	// The service builds URLs against window.location; the node project has no
	// window, so give it one that is only ever used as a base.
	(globalThis as unknown as { window: unknown }).window = {
		location: { href: 'http://127.0.0.1:8080/' }
	};
});

afterEach(() => {
	globalThis.fetch = originalFetch;
	vi.restoreAllMocks();
});

describe('errorFromResponse', () => {
	it('carries the server message verbatim', async () => {
		for (const { status, message } of AUDIT_CASES) {
			const err = await errorFromResponse(errorResponse(status, message), 'Generation failed');
			expect(err.message).toBe(message);
		}
	});

	it('falls back to the status only when there is nothing to quote', async () => {
		const err = await errorFromResponse(
			new Response('<html>502 Bad Gateway</html>', { status: 502 }),
			'Generation failed'
		);
		// It must still say SOMETHING actionable -- an empty message is the
		// silence this replaced.
		expect(err.message).not.toBe('');
		expect(err.message).toContain('502');
	});
});

describe('ImageGenerationService.generate error surfacing', () => {
	// THE BITE. Every case here sets `stream: true`, which is what the UI sends
	// and what the old condition made the service ignore. Substituting
	// `stream: false` would make these pass against the broken code, so the flag
	// is the assertion.
	for (const { status, message } of AUDIT_CASES) {
		it(`rejects with the server's own message on ${status} with stream:true`, async () => {
			globalThis.fetch = vi.fn(async () => errorResponse(status, message)) as never;

			await expect(
				ImageGenerationService.generate({ prompt: 'a red bicycle', stream: true })
			).rejects.toThrow(message);
		});
	}

	it('rejects on a non-OK response whether or not streaming was requested', async () => {
		const { status, message } = AUDIT_CASES[0];
		globalThis.fetch = vi.fn(async () => errorResponse(status, message)) as never;

		await expect(ImageGenerationService.generate({ prompt: 'x', stream: false })).rejects.toThrow(
			message
		);
		await expect(ImageGenerationService.generate({ prompt: 'x', stream: true })).rejects.toThrow(
			message
		);
	});

	it('still resolves a successful streaming response to the Response itself', async () => {
		const ok = new Response('data: {"step":1,"total_steps":20,"progress":0.05}\n\n', {
			status: 200,
			headers: { 'Content-Type': 'text/event-stream' }
		});
		globalThis.fetch = vi.fn(async () => ok) as never;

		const res = await ImageGenerationService.generate({ prompt: 'x', stream: true });
		expect(res.ok).toBe(true);
	});
});

describe('ImageGenerationService.handleSSEStream', () => {
	// The second, independent guard. This function is public and is handed a
	// Response by callers that may not have checked it; it used to parse the JSON
	// error body as a stream and return null, which is precisely how a failure
	// became a no-op.
	for (const { status, message } of AUDIT_CASES) {
		it(`reports ${status} through onError instead of returning null`, async () => {
			const onError = vi.fn();
			const onComplete = vi.fn();

			await expect(
				ImageGenerationService.handleSSEStream(errorResponse(status, message), {
					onError,
					onComplete
				})
			).rejects.toThrow(message);

			expect(onError).toHaveBeenCalledTimes(1);
			expect((onError.mock.calls[0][0] as Error).message).toBe(message);
			expect(onComplete).not.toHaveBeenCalled();
		});
	}

	it('still parses a real stream', async () => {
		const body =
			'data: {"step":5,"total_steps":20,"progress":0.25}\n\n' +
			'data: {"created":1,"data":[{"b64_json":"AAAA"}]}\n\n' +
			'data: [DONE]\n\n';
		const onProgress = vi.fn();
		const onComplete = vi.fn();

		const result = await ImageGenerationService.handleSSEStream(
			new Response(body, { status: 200 }),
			{ onProgress, onComplete }
		);

		expect(onProgress).toHaveBeenCalledTimes(1);
		expect(onComplete).toHaveBeenCalledTimes(1);
		expect(result?.data[0].b64_json).toBe('AAAA');
	});

	it('returns once the terminal result is parsed even if the stream stays open', async () => {
		// Production kept the SSE connection open after the result event, and
		// the old loop waited for stream close even though it already held the
		// complete response. The chat tool await never resolved, so the agent
		// loop never reached the follow-up turn.
		const encoder = new TextEncoder();
		const id = 'img-' + 'b'.repeat(32);
		const body = new ReadableStream<Uint8Array>({
			start(controller) {
				controller.enqueue(encoder.encode('data: {"id":"' + id + '","status":"pending"}\n\n'));
				controller.enqueue(
					encoder.encode('data: {"created":1,"data":[{"b64_json":"PNG"}]}\n\n')
				);
				// Deliberately never close: an intermediary may hold the
				// connection open after the render has finished.
			}
		});
		const onProgress = vi.fn();
		const onComplete = vi.fn();

		const result = await ImageGenerationService.handleSSEStream(
			new Response(body, { status: 200, headers: { 'X-Generation-Id': id } }),
			{ onProgress, onComplete }
		);

		expect(onProgress).not.toHaveBeenCalled();
		expect(onComplete).toHaveBeenCalledTimes(1);
		expect(result?.data[0].b64_json).toBe('PNG');
	});
});

describe('durable generation SSE lifecycle', () => {
	const id = 'img-' + 'a'.repeat(32);
	const stream = (events: unknown[], header = false) =>
		new Response(
			events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('') + 'data: [DONE]\n\n',
			{ headers: header ? { 'X-Generation-Id': id } : {} }
		);

	it('announces the server ID once across header, pending event, and final result', async () => {
		const onStarted = vi.fn();
		const onComplete = vi.fn();
		await ImageGenerationService.handleSSEStream(
			stream(
				[
					{ id, status: 'pending' },
					{ id, created: 1, data: [{ b64_json: 'PNG' }] }
				],
				true
			),
			{ onStarted, onComplete }
		);
		expect(onStarted).toHaveBeenCalledExactlyOnceWith(id);
		expect(onComplete).toHaveBeenCalledTimes(1);
	});

	it('reports server sampling failure instead of silently leaving an active render', async () => {
		const onStarted = vi.fn(),
			onError = vi.fn(),
			onComplete = vi.fn();
		const result = await ImageGenerationService.handleSSEStream(
			stream([
				{ id, status: 'pending' },
				{ id, error: 'Second image failed' }
			]),
			{ onStarted, onError, onComplete }
		);
		expect(result).toBeNull();
		expect(onStarted).toHaveBeenCalledExactlyOnceWith(id);
		expect(onError).toHaveBeenCalledTimes(1);
		expect(onError.mock.calls[0][0].message).toBe('Second image failed');
		expect(onComplete).not.toHaveBeenCalled();
	});

	it('handles a remote cancellation separately from stream failure', async () => {
		const onCancelled = vi.fn(),
			onError = vi.fn();
		await ImageGenerationService.handleSSEStream(stream([{ id, cancelled: true }]), {
			onCancelled,
			onError
		});
		expect(onCancelled).toHaveBeenCalledTimes(1);
		expect(onError).not.toHaveBeenCalled();
	});

	it('keeps the ID and reports an incomplete stream so recovery can continue', async () => {
		const onStarted = vi.fn(),
			onError = vi.fn();
		await ImageGenerationService.handleSSEStream(stream([{ id, status: 'pending' }]), {
			onStarted,
			onError
		});
		expect(onStarted).toHaveBeenCalledExactlyOnceWith(id);
		expect(onError.mock.calls[0][0].message).toContain('ended before completion');
	});
});
