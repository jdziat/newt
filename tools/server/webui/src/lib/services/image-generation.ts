import { getJsonHeaders } from '$lib/utils';
import type {
	ImageGenerationRequest,
	ImageEditRequest,
	ImageGenerationResponse,
	ImageGenerationStatus,
	ImageSSEEvent,
	HistoryGeneration
} from '$lib/types';

/**
 * Turn a non-OK Response into an Error carrying THE SERVER'S OWN MESSAGE.
 *
 * Verbatim, and that is the point: the server's refusals name the dimension
 * that was too large, the ring reset that discarded the render, the generation
 * already in progress. A generic "Generation failed" in their place is the
 * silence this whole file was fixed to remove, so the fallback is used only
 * when there is genuinely nothing to quote -- a body that is not JSON, or a
 * JSON body with no message.
 */
export async function errorFromResponse(response: Response, fallback: string): Promise<Error> {
	let message = '';
	try {
		const body = await response.json();
		message = body?.error?.message ?? body?.message ?? '';
	} catch {
		// Not JSON. Fall through to the status line rather than throwing a
		// parse error over the top of the real failure.
	}
	return new Error(message || `${fallback}: HTTP ${response.status} ${response.statusText}`.trim());
}

export interface ImageSSECallbacks {
	onStarted?: (id: string) => void;
	onCancelled?: () => void;
	onProgress?: (event: ImageSSEEvent) => void;
	onComplete?: (response: ImageGenerationResponse) => void;
	onError?: (error: Error) => void;
}

export class ImageGenerationService {
	static async generate(params: ImageGenerationRequest, signal?: AbortSignal): Promise<Response> {
		const response = await fetch(
			new URL('./v1/images/generations', window.location.href).toString(),
			{
				method: 'POST',
				headers: getJsonHeaders(),
				body: JSON.stringify({
					...params,
					response_format: params.response_format ?? 'b64_json'
				}),
				signal
			}
		);

		// THE INVERTED CONDITION THAT MADE EVERY IMAGE ERROR SILENT.
		//
		// This used to read `if (!response.ok && !params.stream)`. The UI always
		// sends `stream: true`, so the throw was dead code and a 400/500/503 was
		// returned to the caller as an ordinary Response. It then reached
		// handleSSEStream, which read the JSON error body looking for `data: `
		// lines, found none, invoked no callback and returned null -- so onError
		// never fired, the store's `error` was never set, and the page showed the
		// empty state plus a frozen `0% Step 0/0`, indistinguishable from "still
		// working". The server's messages were good the whole time
		// ("Image dimensions 99999x99999 exceed the maximum supported size",
		// "GPU ring reset detected during render; result discarded"); they were
		// thrown away one layer above the user.
		//
		// Whether the response is a STREAM is irrelevant to whether it FAILED.
		// A non-OK response never carries an SSE body, so there is no case in
		// which streaming makes this throw wrong.
		if (!response.ok) {
			throw await errorFromResponse(response, 'Generation failed');
		}

		return response;
	}

	/**
	 * POST /v1/images/edits -- reference-conditioned generation.
	 *
	 * `params.images` is the n-ary reference array the server takes (1..the
	 * loaded model's `max_reference_images`); `params.image` is its one-element
	 * alias and sending BOTH is a 400 by contract, so callers pick one. A model
	 * whose capabilities report `edit: false` answers 400 with
	 * `code: "unsupported_operation"`, whose message errorFromResponse quotes
	 * verbatim.
	 */
	static async edit(
		params: ImageEditRequest,
		signal?: AbortSignal
	): Promise<ImageGenerationResponse> {
		const response = await fetch(new URL('./v1/images/edits', window.location.href).toString(), {
			method: 'POST',
			headers: getJsonHeaders(),
			body: JSON.stringify({
				...params,
				response_format: params.response_format ?? 'b64_json'
			}),
			signal
		});

		if (!response.ok) {
			throw await errorFromResponse(response, 'Edit failed');
		}

		return response.json();
	}

	static async getStatus(): Promise<ImageGenerationStatus> {
		const response = await fetch(new URL('./v1/images/status', window.location.href).toString(), {
			headers: getJsonHeaders()
		});

		if (!response.ok) {
			throw await errorFromResponse(response, 'Failed to get status');
		}

		return response.json();
	}

	static async getGeneration(id: string): Promise<HistoryGeneration | null> {
		if (!/^img-[A-Za-z0-9]{32}$/.test(id)) throw new Error('Invalid image generation ID');
		const url = new URL(`./v1/images/generations/${id}`, window.location.href);
		const response = await fetch(url.toString(), { headers: getJsonHeaders() });
		if (response.status === 404) return null;
		if (!response.ok) throw await errorFromResponse(response, 'Failed to recover image generation');
		return response.json();
	}

	static async handleSSEStream(
		response: Response,
		callbacks: ImageSSECallbacks
	): Promise<ImageGenerationResponse | null> {
		// A SECOND, INDEPENDENT GUARD, not a duplicate of the one in generate().
		//
		// This function is public and is handed a Response by callers that did
		// not necessarily check it; it used to parse a JSON error body as an SSE
		// stream and return null, which is how a failure became a no-op. It
		// refuses to treat a failed response as a stream at all, so no caller can
		// reintroduce the silence by forgetting to check `ok` first.
		if (!response.ok) {
			const error = await errorFromResponse(response, 'Generation failed');
			callbacks.onError?.(error);
			throw error;
		}

		const reader = response.body?.getReader();
		if (!reader) throw new Error('No response body');

		const decoder = new TextDecoder();
		let buffer = '';
		let finalResponse: ImageGenerationResponse | null = null;
		let announcedId: string | undefined;
		let cancelled = false;
		const announce = (id: unknown) => {
			if (typeof id === 'string' && /^img-[A-Za-z0-9]{32}$/.test(id) && id !== announcedId) {
				announcedId = id;
				callbacks.onStarted?.(id);
			}
		};
		const parseLine = (line: string) => {
			const trimmed = line.trim();
			if (!trimmed.startsWith('data:')) return;
			const data = trimmed.slice(5).trim();
			if (!data || data === '[DONE]') return;
			let parsed;
			try {
				parsed = JSON.parse(data);
			} catch {
				return;
			}
			if (!parsed || typeof parsed !== 'object') return;
			announce(parsed.id);
			if (parsed.error) {
				throw new Error(
					typeof parsed.error === 'string'
						? parsed.error
						: parsed.error.message || 'Image generation failed'
				);
			}
			if (parsed.cancelled) {
				cancelled = true;
				callbacks.onCancelled?.();
			} else if (Array.isArray(parsed.data)) {
				finalResponse = parsed as ImageGenerationResponse;
				callbacks.onComplete?.(finalResponse);
			} else if (parsed.step !== undefined) {
				callbacks.onProgress?.(parsed as ImageSSEEvent);
			}
		};

		try {
			announce(response.headers.get('X-Generation-Id'));
			while (true) {
				const { value, done } = await reader.read();
				if (done) break;
				buffer += decoder.decode(value, { stream: true });
				const lines = buffer.split('\n');
				buffer = lines.pop() || '';
				for (const line of lines) {
					parseLine(line);
					// The terminal result is the contract. Do not wait for the
					// transport to close: an intermediary may keep an SSE
					// connection alive after the generation has completed.
					if (finalResponse || cancelled) break;
				}
				if (finalResponse || cancelled) break;
			}
			if (!finalResponse && !cancelled) {
				buffer += decoder.decode();
				if (buffer.trim()) parseLine(buffer);
			}
			if (!finalResponse && !cancelled)
				throw new Error(
					'Image generation stream ended before completion; checking retained output.'
				);
		} catch (error) {
			if (error instanceof Error && error.name !== 'AbortError') callbacks.onError?.(error);
		} finally {
			reader.releaseLock();
		}
		return finalResponse;
	}
	/**
	 * Forget EVERY image generation on the server (DELETE /v1/images/history):
	 * artifacts and history rows. The gallery's "Clear images" uses this rather
	 * than a delete per row, for the same reason videos do: the browser cannot
	 * name rows it never held, and a row whose artifacts are already gone
	 * answered 404 and aborted the loop (2026-09-15, "Image generation not
	 * found").
	 */
	static async deleteAllHistory(): Promise<number> {
		// ?confirm=delete-all: see the server route; an unconfirmed bulk delete
		// is refused so no probe can empty the gallery (2026-09-15).
		const response = await fetch(new URL('./v1/images/history?confirm=delete-all', window.location.href), {
			method: 'DELETE', headers: getJsonHeaders()
		});
		if (response.status === 501 || response.status === 404) return 0;
		if (!response.ok) throw await errorFromResponse(response, 'Failed to clear image history');
		const body = await response.json().catch(() => ({}));
		return typeof body?.deleted === 'number' ? body.deleted : 0;
	}

	static async deleteGeneration(id: string): Promise<void> {
		const response = await fetch(new URL(`./v1/images/generations/${encodeURIComponent(id)}`, window.location.href), {
			method: 'DELETE', headers: getJsonHeaders()
		});
		// Local-only UUIDs have no server row and may be rejected as malformed;
		// either way the browser record can still be removed locally.
		if (response.status === 400 || response.status === 404 || response.status === 501) return;
		if (!response.ok) throw await errorFromResponse(response, 'Failed to delete image');
	}

}
