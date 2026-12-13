import { imageStore } from '$lib/stores/image-generation.svelte';
import type { ApiChatCompletionTool, ApiChatCompletionToolCall } from '$lib/types/api';

/**
 * THE CHAT'S IMAGE TOOL: "draw me a fox" answered with a fox.
 *
 * WHY IT RUNS IN THE BROWSER AND NOT INSIDE THE CHAT TURN ON THE SERVER.
 *
 * A render is seconds to minutes. Executing it inside the proxied
 * /v1/chat/completions request would hold that HTTP connection open for the
 * whole render with nothing to say, and the connection is the only thing the
 * user's browser is watching -- no step counter, no preview, no cancel, and a
 * proxy timeout in the middle loses the render with no way to recover it. The
 * browser already owns all four of those for /v1/images/generations: the SSE
 * stream drives the bottom activity bar, the preview thumbnails, the Cancel
 * button and the gallery row. Running the tool here reuses every one of them
 * and adds no new server state.
 *
 * WHAT THE MODEL GETS BACK IS METADATA, NOT THE IMAGE. The PNG reaches the
 * user as an attachment on the assistant's message (see chatStore); the tool
 * RESULT carries the id, the size and the elapsed time. Feeding a base64 PNG
 * back into the context would cost thousands of tokens, and the chat model is
 * usually not a vision model, so it could not read it anyway.
 *
 * WHICH MODEL IT RENDERS WITH is the router's `image_model` setting
 * (GET/POST /v1/settings), never a constant in this file. With no image model
 * configured, `buildImageTool` is not called and the model is never told the
 * tool exists -- a tool it cannot run is worse than no tool.
 */
export const IMAGE_TOOL_NAME = 'generate_image';

/** What the model asked for, once its arguments have survived parsing. */
export interface ImageToolCall {
	id: string;
	prompt: string;
	size?: string;
	/**
	 * What the model called this picture, so a later call can name it: the
	 * keyframe list for generate_video refers to pictures by label first.
	 */
	label?: string;
}

export function buildImageTool(): ApiChatCompletionTool {
	return {
		type: 'function',
		function: {
			name: IMAGE_TOOL_NAME,
			description:
				'Render an image from a text prompt and show it to the user in this conversation. ' +
				'Use it whenever the user asks for a picture, drawing, illustration, photograph, ' +
				'render or logo. The image is displayed automatically; after it renders, acknowledge ' +
				'it in one short sentence rather than describing it.',
			parameters: {
				type: 'object',
				properties: {
					prompt: {
						type: 'string',
						description:
							'A detailed description of the image to render, in English. Describe the ' +
							'subject, the setting, the lighting and the style. This is a diffusion ' +
							'prompt, not a conversation: write it as a description, not a request.'
					},
					label: {
						type: 'string',
						description:
							'Optional. A short name for this picture, like "wide" or "dusk", so you ' +
							'can refer back to it later, including as a keyframe for generate_video.'
					},
					size: {
						type: 'string',
						description:
							'Optional. WIDTHxHEIGHT in pixels, each a multiple of 8, e.g. "1024x1024" ' +
							'for square, "1344x768" for landscape, "768x1344" for portrait.'
					}
				},
				required: ['prompt']
			}
		}
	};
}

/**
 * Find the first `generate_image` call in the serialized `toolCalls` a message
 * carries, or null. Returns null rather than throwing for every malformed
 * shape: a model that emits broken arguments must leave the transcript intact
 * (the tool-call badge still renders) instead of failing the whole turn.
 */
/**
 * EVERY CALL IN THE TURN, NOT THE FIRST.
 *
 * A model asked for a six frame storyboard emits six `generate_image` calls in
 * one assistant turn. This used to return on the first match and the caller
 * then cleared the tool-call list, so five renders were discarded before
 * anything was drawn, with no error and nothing said about it.
 *
 * A malformed entry is skipped rather than failing the batch: one unparseable
 * argument blob should not cost the five calls around it.
 */
export function parseImageToolCalls(serialized: string | undefined | null): ImageToolCall[] {
	if (!serialized || !serialized.trim()) return [];
	let calls: unknown;
	try {
		calls = JSON.parse(serialized);
	} catch {
		return [];
	}
	if (!Array.isArray(calls)) return [];

	const out: ImageToolCall[] = [];
	for (const raw of calls as ApiChatCompletionToolCall[]) {
		if (raw?.function?.name !== IMAGE_TOOL_NAME) continue;
		let args: Record<string, unknown>;
		try {
			args = JSON.parse(raw.function.arguments || '{}');
		} catch {
			continue;
		}
		const prompt = typeof args.prompt === 'string' ? args.prompt.trim() : '';
		if (!prompt) continue;
		const size = typeof args.size === 'string' && /^\d+x\d+$/.test(args.size) ? args.size : undefined;
		const label = typeof args.label === 'string' ? args.label.trim().slice(0, 40) : '';
		out.push({ id: raw.id || `${IMAGE_TOOL_NAME}-${out.length + 1}`, prompt, size, ...(label ? { label } : {}) });
	}
	return out;
}

/** The first call in the turn, for callers that only ever want one. */
export function parseImageToolCall(serialized: string | undefined | null): ImageToolCall | null {
	return parseImageToolCalls(serialized)[0] ?? null;
}

export interface ImageToolResult {
	/** The JSON string handed back to the model as the tool's result. */
	toolContent: string;
	/** A `data:` URL, present only when a render actually produced an image. */
	imageDataUrl?: string;
	prompt: string;
}

/**
 * Run one tool call. Never throws: a refused or failed render comes back as a
 * tool result whose `error` is the SERVER'S OWN message, so the model can tell
 * the user what went wrong ("Image dimensions ... exceed the maximum supported
 * size") instead of silently producing nothing.
 */
export async function runImageToolCall(
	call: ImageToolCall,
	settings: { model?: string | null; lora?: string | null; scale?: number }
): Promise<ImageToolResult> {
	const started = Date.now();
	try {
		const response = await imageStore.generate({
			prompt: call.prompt,
			...(call.size ? { size: call.size } : {}),
			...(settings.model ? { model: settings.model } : {}),
			...(settings.lora ? { lora: { name: settings.lora, scale: settings.scale ?? 1 } } : {}),
			stream: true
		});
		const b64 = response?.data?.[0]?.b64_json;
		if (!b64) {
			return {
				prompt: call.prompt,
				toolContent: JSON.stringify({
					status: 'error',
					error: imageStore.error || 'the render produced no image'
				})
			};
		}
		// THE SERVER'S WARNINGS REACH THE USER THROUGH THE MODEL. A render can
		// succeed and still not be the render the user meant -- an in-context
		// adapter merged with no reference to read, a cfg_scale a distilled
		// checkpoint discards. Nothing in this chat surface shows the response
		// body, so a warning that stops here is a warning nobody sees. Handing
		// the model the sentences (not the codes) lets it say what happened in
		// its own reply, which is the only place the user is looking.
		const warnings = (response.warnings ?? [])
			.map((w) => w?.message)
			.filter((m): m is string => typeof m === 'string' && m.length > 0);
		return {
			prompt: call.prompt,
			imageDataUrl: `data:image/png;base64,${b64}`,
			toolContent: JSON.stringify({
				status: 'ok',
				size: call.size ?? 'the model default',
				seconds: Math.round((Date.now() - started) / 100) / 10,
				...(warnings.length
					? {
							warnings,
							note: 'The image is already displayed to the user. Acknowledge it in one short sentence, then tell the user what each warning says, in your own words.'
						}
					: {
							note: 'The image is already displayed to the user. Acknowledge it in one short sentence; do not describe its contents.'
						})
			})
		};
	} catch (error) {
		return {
			prompt: call.prompt,
			toolContent: JSON.stringify({
				status: 'error',
				error: error instanceof Error ? error.message : String(error)
			})
		};
	}
}
