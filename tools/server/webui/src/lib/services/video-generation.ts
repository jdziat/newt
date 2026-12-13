import { getJsonHeaders } from '$lib/utils';
import { errorFromResponse } from '$lib/services/image-generation';
import type {
	VideoGenerationRequest,
	VideoGenerationResponse,
	VideoGenerationStatus,
	VideoModelsStatus,
	VideoModelLoadResponse,
	HistoryGeneration,
	HistoryListResponse
} from '$lib/types';

export class VideoGenerationService {
	static async generate(
		params: VideoGenerationRequest,
		signal?: AbortSignal
	): Promise<VideoGenerationResponse> {
		const response = await fetch(
			new URL('./v1/videos/generations', window.location.href).toString(),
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

		if (!response.ok) {
			throw await errorFromResponse(response, 'Generation failed');
		}

		return response.json();
	}

	/**
	 * THERE IS NO `fromImage` HERE ANY MORE, AND THAT IS THE POINT (P1-1).
	 *
	 * The UI used to POST to /v1/videos/from-image. That endpoint still exists
	 * and is still correct for what it is -- the SVD/Wan path -- but it is the
	 * wrong destination for this UI:
	 *
	 *   - it takes NO prompt, and whitelists `model` to svd|svd-xt;
	 *   - it carries motion_bucket_id, which means nothing to LTX-2.5;
	 *   - it calls the one-argument encoder, so an LTX-2.5 render routed there
	 *     silently LOSES ITS AUDIO TRACK (server-video.cpp documents this);
	 *   - on a host with no SVD model installed it cannot run at all.
	 *
	 * `image` on /v1/videos/generations is the working path: t2v and i2v are one
	 * pipeline with one extra argument, and every other field -- prompt, frames,
	 * fps, seed, steps, the audio handling, the muxer, the DB row -- keeps
	 * working unchanged. `generate()` above carries it.
	 *
	 * The type is still exported for any non-UI caller; nothing in the UI builds
	 * one.
	 */

	/**
	 * Past generations from the SERVER'S database, not from this browser.
	 *
	 * P1-12. Both endpoints have existed since they were written and the webui
	 * referenced neither, so "history" meant "this browser's IndexedDB" -- clear
	 * site data, or open the console on a different machine, and a fleet's worth
	 * of renders was gone.
	 *
	 * 501 IS A NORMAL ANSWER, NOT AN ERROR. The route returns it when the server
	 * was started without --db-connection, which is a supported configuration;
	 * the caller then has local history only. Distinguished from a real failure
	 * so the UI can stay quiet in the first case and speak up in the second.
	 */
	/**
	 * Forget one video generation on the server. The server holds only the
	 * ROW (the mp4 bytes live in this browser), so this is what makes a
	 * cleared gallery stay cleared across a reload. 501 (no database) and 404
	 * (already gone) both mean "nothing on the server to forget" and resolve.
	 */
	/**
	 * Forget EVERY video generation on the server (DELETE /v1/videos/history).
	 * The gallery's "Clear videos" uses this rather than a delete per row: a
	 * clip rendered in this browser carries a client-side UUID, while the
	 * server keyed the same render as `vid-...`, so per-row deletes could not
	 * reach the server rows at all (2026-09-15: they came back on reload, and
	 * the UUID was refused with "Invalid video generation ID").
	 */
	static async deleteAllHistory(): Promise<number> {
		// ?confirm=delete-all: the server refuses an unconfirmed bulk delete, so
		// a probe or a stray request cannot empty the gallery (2026-09-15).
		const response = await fetch(new URL('./v1/videos/history?confirm=delete-all', window.location.href), {
			method: 'DELETE',
			headers: getJsonHeaders()
		});
		if (response.status === 501) return 0; // no database: nothing server-side to forget
		if (!response.ok) throw await errorFromResponse(response, 'Failed to clear video history');
		const body = await response.json().catch(() => ({}));
		return typeof body?.deleted === 'number' ? body.deleted : 0;
	}

	static async deleteGeneration(id: string): Promise<void> {
		const response = await fetch(
			new URL(`./v1/videos/history/${encodeURIComponent(id)}`, window.location.href),
			{ method: 'DELETE', headers: getJsonHeaders() }
		);
		// 501 no database, 404 already gone, 400 an id this server never issued
		// (a clip rendered in this browser carries a client-side UUID): all
		// three mean "nothing on the server to forget", not a failure.
		if (response.status === 501 || response.status === 404 || response.status === 400) return;
		if (!response.ok) throw await errorFromResponse(response, 'Failed to delete video');
	}

	static async getHistory(kind: 'images' | 'videos', limit = 200): Promise<HistoryGeneration[] | null> {
		const rows: HistoryGeneration[] = [];
		for (let offset = 0; ; offset += limit) {
			const url = new URL(`./v1/${kind}/history`, window.location.href);
			url.searchParams.set('limit', String(limit));
			url.searchParams.set('offset', String(offset));
			const response = await fetch(url.toString(), { headers: getJsonHeaders() });
			if (response.status === 501) return null;
			if (!response.ok) throw await errorFromResponse(response, 'Failed to load generation history');
			const body = (await response.json()) as HistoryListResponse;
			const page = Array.isArray(body?.data) ? body.data : [];
			rows.push(...page);
			if (page.length < limit) return rows;
		}
	}

	/**
	 * Load a video model into the SERVER'S VIDEO CONTEXT.
	 *
	 * NOT the same thing as POST /v1/diffusion/models/load, and that difference
	 * is the whole of the locked frame stepper. The diffusion loader fills
	 * `server_diffusion_ctx` -- the IMAGE pipeline -- and never touches the video
	 * context, so selecting a video model there produced `model_loaded: true`
	 * from the diffusion status and `model_loaded: false` with an empty
	 * `frames.valid` from /v1/videos/status at the same instant. The stepper
	 * reads the second, found nothing to offer, and disabled itself at 1 frame
	 * for every video model on every host.
	 *
	 * Resolves once the model is resident, polling readiness after an async 202
	 * response while retaining compatibility with synchronous 200 responses.
	 */
	static async loadModel(
		modelId: string,
		options: { lora?: string; loraScale?: number; timeoutMs?: number } = {}
	): Promise<VideoModelLoadResponse> {
		// A TIMEOUT, BECAUSE A HUNG LOAD USED TO FREEZE THE PICKER INDEFINITELY.
		//
		// Phase 1 review F3: this route blocked on the render mutex with no
		// fast-path refusal, so a load issued during a render never answered and
		// the caller awaited it with `modelLoading = true` forever. The server
		// now 503s that case in microseconds -- but a client that can only be
		// correct because the server is is not a client that recovers, and a
		// genuine multi-gigabyte load can still take minutes. The ceiling is
		// generous enough not to abort real work and finite enough that the UI
		// always gets its state back.
		const controller = new AbortController();
		const { lora, loraScale, timeoutMs = 180_000 } = options;
		const timer = setTimeout(() => controller.abort(), timeoutMs);

		try {
			const response = await fetch(
				new URL('./v1/videos/models/load', window.location.href).toString(),
				{
					method: 'POST',
					headers: getJsonHeaders(),
					// THE ADAPTER RIDES ON THE LOAD REQUEST. It is merged into the
					// weights server-side, so there is no separate "apply" call the
					// way the image LoRA stack has; omitting it here silently loads
					// the base model, which is the failure the server's typed check
					// exists to catch and this client must not cause.
					body: JSON.stringify(
						lora
							? { model: modelId, lora, lora_scale: loraScale ?? 1 }
							: { model: modelId }
					),
					signal: controller.signal
				}
			);

			if (!response.ok) {
				throw await errorFromResponse(response, 'Failed to load video model');
			}

			if (response.status !== 202) return await response.json();

			// Accepted means the background loader owns the slot, not that its
			// model is resident. Keep the caller's loading guard until readiness.
			for (;;) {
				controller.signal.throwIfAborted();
				const poll = await fetch(new URL('./v1/videos/models/status', window.location.href), {
					headers: getJsonHeaders(),
					signal: controller.signal
				});
				if (!poll.ok) throw await errorFromResponse(poll, 'Failed to check video model loading');
				const status = await poll.json();
				if (status.state === 'failed' || status.error) {
					throw new Error(status.error || `Loading '${modelId}' failed`);
				}
				if (status.state === 'ready') {
					const normalize = (path: string) => path.replaceAll('\\', '/');
					const requested = normalize(modelId);
					const actual = typeof status.model === 'string' ? normalize(status.model) : '';
					const sameModel = requested.includes('/')
						? actual === requested
						: actual.split('/').at(-1) === requested;
					if (!sameModel) {
						throw new Error(
							'The loaded video model changed before this selection finished. Select your model again.'
						);
					}
					return {
						object: 'video_model',
						model: status.model,
						model_loaded: true,
						model_type: status.frames?.model_type ?? '',
						width: status.width,
						height: status.height,
						frames: status.frames,
						lora: status.lora,
						lora_scale: status.lora_scale
					};
				}
				if (status.state !== 'loading')
					throw new Error(
						`Video model loading stopped (${status.state ?? 'unknown state'}). Select your model again.`
					);
				await new Promise((resolve) => setTimeout(resolve, 250));
			}
		} catch (err) {
			if (err instanceof Error && err.name === 'AbortError') {
				throw new Error(
					`Loading '${modelId}' did not finish within ${Math.round(timeoutMs / 1000)}s. ` +
						'The model may still be loading on the server. Refresh the model list to check its state.'
				);
			}
			throw err;
		} finally {
			clearTimeout(timer);
		}
	}

	/**
	 * The MODEL slot's status, which is a different document from getStatus().
	 *
	 * `carry_frames` (how many pixel frames the server can continue a shot
	 * from) lives here and NOT on /v1/videos/status, which reports the running
	 * render. Reading the wrong one yields undefined, and a Continue control
	 * that is never enabled.
	 */
	static async getModelsStatus(): Promise<VideoModelsStatus> {
		const response = await fetch(
			new URL('./v1/videos/models/status', window.location.href).toString(),
			{ headers: getJsonHeaders() }
		);
		if (!response.ok) {
			throw await errorFromResponse(response, 'Failed to get the video model status');
		}
		return response.json();
	}

	static async getStatus(): Promise<VideoGenerationStatus> {
		const response = await fetch(new URL('./v1/videos/status', window.location.href).toString(), {
			headers: getJsonHeaders()
		});

		if (!response.ok) {
			throw await errorFromResponse(response, 'Failed to get video status');
		}

		return response.json();
	}
}
