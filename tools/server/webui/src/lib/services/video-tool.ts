import { videoStore } from '$lib/stores/video-generation.svelte';
import {
	MAX_KEYFRAMES,
	MAX_REFERENCES,
	resolveKeyframes,
	resolveReferenceArtifacts,
	type KeyframeRequest,
	type RenderedArtifact
} from '$lib/services/video-keyframes';
import type { ApiChatCompletionTool, ApiChatCompletionToolCall } from '$lib/types/api';

/**
 * Re-exported so the chat tool's schema and the resolver that feeds the
 * request cannot disagree about the adapter's trained ceiling.
 */
export { MAX_REFERENCES } from '$lib/services/video-keyframes';

/**
 * THE CHAT'S VIDEO TOOL: "now animate it" answered with a clip.
 *
 * It is the image tool's sibling and shares its whole rationale (see
 * image-tool.ts): the render runs in the BROWSER so the activity bar, the
 * progress poll and Cancel all keep working, and the model gets METADATA back,
 * never the clip.
 *
 * WHAT IS DIFFERENT, AND WHY EACH DIFFERENCE EXISTS:
 *
 * 1. LTX-2.5 ACCEPTS ONLY 1 + 8k FRAMES. A caller that multiplies seconds by
 *    fps produces 120 for the most ordinary request there is ("five seconds"),
 *    and the server refuses it. `framesForSeconds` is that arithmetic done
 *    correctly, in one place, because the chat model cannot be trusted to know
 *    a temporal-compression rule and should not have to.
 *
 * 2. `animate_last_image` IS WHAT MAKES THIS A PIPELINE. Without it the two
 *    tools are islands: the model draws a fox, then renders a completely
 *    different fox moving. With it, the PNG the image tool just produced
 *    becomes frame 0, which is the join the whole chat -> image -> video flow
 *    is made of.
 *
 * 3. `continue_previous` IS HOW A CLIP GETS LONGER THAN ONE REQUEST. The
 *    server holds the previous render's tail latents and starts from them
 *    (`continue: true`), so a sequence of calls is one continuous shot rather
 *    than a cut. It CANNOT carry an image: the server refuses that combination
 *    by name, because frame 0 is already the previous clip's tail.
 */
export const VIDEO_TOOL_NAME = 'generate_video';

/** The one-request ceiling the server enforces (LTX2_MAX_RENDER_FRAMES). */
const MAX_FRAMES = 2881;

/**
 * What the server renders when the caller names no length. Keyframe positions
 * have to be placed against SOME clip length, and guessing shorter than the
 * real one would push a late keyframe past the end.
 */
const DEFAULT_FRAMES = 121;

/**
 * Frames for a wanted duration, of the form LTX-2.5 accepts: 1 + 8k.
 *
 * Rounds to the NEAREST valid count rather than down, so "one second" is 25
 * frames and not 17, and clamps to the ceiling the server would refuse at. A
 * clip is never zero-length: k is at least 1.
 */
export function framesForSeconds(seconds: number, fps: number): number {
	const wanted = Math.max(1, Math.round(seconds * fps));
	const k = Math.max(1, Math.round((wanted - 1) / 8));
	return Math.min(MAX_FRAMES, 1 + 8 * k);
}

/** What the model asked for, once its arguments have survived parsing. */
export interface VideoToolCall {
	id: string;
	prompt: string;
	seconds?: number;
	animateLastImage?: boolean;
	continuePrevious?: boolean;
	/**
	 * Pictures the turn already rendered, named by their label or their
	 * position, that the clip has to pass through. Resolved against what was
	 * actually rendered by resolveKeyframes before the request is built.
	 */
	keyframes?: KeyframeRequest[];
	/**
	 * SUBJECT references the clip has to show, named by their label or their
	 * position among this turn's rendered stills. A subject is not a keyframe:
	 * it belongs at no frame of the output, which is why it is its own field
	 * and not a keyframe with a null position. Resolved to base64 by
	 * resolveReferenceArtifacts before the request is built.
	 */
	references?: string[];
}

export function buildVideoTool(): ApiChatCompletionTool {
	return {
		type: 'function',
		function: {
			name: VIDEO_TOOL_NAME,
			description:
				'Render a short video clip and show it to the user in this conversation. Use it when ' +
				'the user asks for a video, clip, animation or shot, or asks to bring a picture to ' +
				'life. Rendering takes minutes. The clip is displayed automatically; afterwards, ' +
				'acknowledge it in one short sentence rather than describing it.',
			parameters: {
				type: 'object',
				properties: {
					prompt: {
						type: 'string',
						description:
							'A detailed description of the shot, in English: the subject, the camera ' +
							'motion, the shot type, the lighting and the soundscape. This is a diffusion ' +
							'prompt, not a conversation. Longer is better; the model was trained on ' +
							'150 to 220 word captions and a short one renders off-distribution.'
					},
					seconds: {
						type: 'number',
						description:
							'Optional. How long the clip should be, in seconds. USE THE DURATION THE ' +
							'USER ASKED FOR: if they say sixty seconds, pass 60, however long that ' +
							'takes. Default to about 5 when they do not say.'
					},
					animate_last_image: {
						type: 'boolean',
						description:
							'Optional. True to start the clip from the picture you rendered earlier in ' +
							'this conversation, so it moves instead of being a different scene. Use it ' +
							'whenever the user asks to animate or bring to life something you drew.'
					},
					references: {
						type: 'array',
						description:
							'Optional. SUBJECTS that must appear in the clip, named the same way as ' +
							'keyframes: the `label` you gave generate_image, or its position ("1" ' +
							'for the first picture you drew), at most ' +
							String(MAX_REFERENCES) +
							'. ' +
							'A reference says "this character looks like this" and may appear ' +
							'throughout; it is NOT a frame the clip passes through, so use ' +
							'keyframes for poses and story beats instead.',
						items: { type: 'string' }
					},
					keyframes: {
						type: 'array',
						description:
							'Optional. Pictures you already rendered in this conversation that the ' +
							'clip must pass through, in order, at most ' +
							String(MAX_KEYFRAMES) +
							'. Name each one by the `label` you gave generate_image, or by its ' +
							'position ("1" for the first picture you drew). Cannot be combined ' +
							'with animate_last_image or continue_previous.',
						items: {
							type: 'object',
							properties: {
								image: { type: 'string', description: 'The label, or the position as a number.' },
								at_seconds: {
									type: 'number',
									description: 'Where in the clip it belongs. Omit them all to spread evenly.'
								}
							},
							required: ['image']
						}
					},
					continue_previous: {
						type: 'boolean',
						description:
							'Optional. True to continue the clip you rendered earlier in this ' +
							'conversation from exactly where it ended, as one continuous shot. Use it ' +
							'to build a longer sequence a few seconds at a time. Cannot be combined ' +
							'with animate_last_image.'
					}
				},
				required: ['prompt']
			}
		}
	};
}

/**
 * Find the first `generate_video` call in a message's serialized `toolCalls`,
 * or null. Null rather than throwing for every malformed shape, for the same
 * reason as the image tool: a broken argument object must leave the transcript
 * intact instead of failing the whole turn.
 */
/**
 * EVERY CLIP THE TURN ASKED FOR. See parseImageToolCalls: returning only the
 * first silently discarded the rest of a multi-shot request.
 */
export function parseVideoToolCalls(serialized: string | undefined | null): VideoToolCall[] {
	if (!serialized || !serialized.trim()) return [];
	let calls: unknown;
	try {
		calls = JSON.parse(serialized);
	} catch {
		return [];
	}
	if (!Array.isArray(calls)) return [];

	const out: VideoToolCall[] = [];
	for (const raw of calls as ApiChatCompletionToolCall[]) {
		if (raw?.function?.name !== VIDEO_TOOL_NAME) continue;
		let args: Record<string, unknown>;
		try {
			args = JSON.parse(raw.function.arguments || '{}');
		} catch {
			continue;
		}
		const prompt = typeof args.prompt === 'string' ? args.prompt.trim() : '';
		if (!prompt) continue;
		const keyframes: KeyframeRequest[] = [];
		if (Array.isArray(args.keyframes)) {
			for (const entry of args.keyframes) {
				if (!entry || typeof entry !== 'object') continue;
				const k = entry as Record<string, unknown>;
				const image = typeof k.image === 'string' ? k.image.trim() : '';
				if (!image) continue;
				keyframes.push({
					image,
					...(typeof k.at_seconds === 'number' ? { at_seconds: k.at_seconds } : {})
				});
			}
		}
		const references: string[] = [];
		if (Array.isArray(args.references)) {
			for (const entry of args.references) {
				if (typeof entry !== 'string') continue;
				const ref = entry.trim();
				if (!ref) continue;
				references.push(ref);
			}
		}
		out.push({
			id: raw.id || `${VIDEO_TOOL_NAME}-${out.length + 1}`,
			prompt,
			seconds: typeof args.seconds === 'number' && args.seconds > 0 ? args.seconds : undefined,
			animateLastImage: args.animate_last_image === true,
			continuePrevious: args.continue_previous === true,
			...(references.length ? { references } : {}),
			...(keyframes.length ? { keyframes } : {})
		});
	}
	return out;
}

/** The first clip in the turn, for callers that only ever want one. */
export function parseVideoToolCall(serialized: string | undefined | null): VideoToolCall | null {
	return parseVideoToolCalls(serialized)[0] ?? null;
}

export interface VideoToolResult {
	/** The JSON string handed back to the model as the tool's result. */
	toolContent: string;
	/** A `data:` URL, present only when a render actually produced a clip. */
	videoDataUrl?: string;
	prompt: string;
}

export interface VideoToolSettings {
	model?: string | null;
	/** The base64 PNG the image tool rendered in this conversation, if any. */
	lastImageB64?: string | null;
	fps?: number;
	/**
	 * Every picture this turn rendered, oldest first, so a keyframe named by
	 * label or position can be resolved to its bytes.
	 */
	rendered?: RenderedArtifact[];
}

/**
 * Run one tool call. Never throws: a refused or failed render comes back as a
 * tool result whose `error` is the SERVER'S OWN message, so the model can tell
 * the user what went wrong instead of silently producing nothing.
 */
export async function runVideoToolCall(
	call: VideoToolCall,
	settings: VideoToolSettings
): Promise<VideoToolResult> {
	const started = Date.now();
	const fps = settings.fps ?? 24;

	// ASKED TO ANIMATE SOMETHING THAT ISN'T THERE. Rendering a fresh scene
	// instead would answer a different request, and the user would see a clip
	// of the wrong subject with nothing saying why -- so this refuses in a
	// sentence the model can pass on.
	if (call.animateLastImage && !call.continuePrevious && !settings.lastImageB64) {
		return {
			prompt: call.prompt,
			toolContent: JSON.stringify({
				status: 'error',
				error:
					'there is no rendered image in this conversation to animate. Render one with ' +
					'generate_image first, or call generate_video again without animate_last_image.'
			})
		};
	}

	// KEYFRAMES WIN OVER IMAGE AND CONTINUE, WHICH THE SERVER REFUSES BY NAME,
	// so the choice is made here rather than letting the request 400.
	const frames = call.seconds ? framesForSeconds(call.seconds, fps) : DEFAULT_FRAMES;

	// REFERENCES ARE SUBJECTS AND COMBINE WITH EVERYTHING. They are resolved
	// against this turn's rendered stills (label or 1-based position), and a
	// name nothing rendered is reported back to the model rather than
	// silently dropped or sent as a 400.
	const resolvedReferences =
		call.references && call.references.length > 0
			? resolveReferenceArtifacts(call.references, settings.rendered ?? [])
			: { references: [] as string[], warnings: [] as string[] };
	const useReferences = resolvedReferences.references.length > 0;
	// Keyframes are resolved after references only so both share the same
	// rendered list; the two conditions are otherwise independent.
	const resolvedKeyframes =
		call.keyframes && call.keyframes.length > 0
			? resolveKeyframes(call.keyframes, settings.rendered ?? [], { frames, fps })
			: { keyframes: [], warnings: [] as string[] };
	const useKeyframes = resolvedKeyframes.keyframes.length > 0;

	try {
		const response = await videoStore.generate({
			prompt: call.prompt,
			...(settings.model ? { model: settings.model } : {}),
			...(call.seconds ? { frames } : {}),
			fps,
			...(useReferences ? { references: resolvedReferences.references } : {}),
			...(useKeyframes ? { keyframes: resolvedKeyframes.keyframes } : {}),
			// `continue` wins over an image: the server refuses both together
			// (frame 0 is already the previous clip's tail), and a continuation
			// that silently became an img2vid would cut instead of continue.
			...(useKeyframes
				? {}
				: call.continuePrevious
					? { continue: true }
					: call.animateLastImage && settings.lastImageB64
						? { image: settings.lastImageB64 }
						: {}),
			response_format: 'b64_json'
		});
		const b64 = response?.data?.[0]?.b64_json;
		if (!b64) {
			return {
				prompt: call.prompt,
				toolContent: JSON.stringify({
					status: 'error',
					error: videoStore.error || 'the render produced no clip'
				})
			};
		}
		const rendered = response?.data?.[0];
		const note = response?.device_note;
		return {
			prompt: call.prompt,
			videoDataUrl: `data:video/mp4;base64,${b64}`,
			toolContent: JSON.stringify({
				status: 'ok',
				// `frames_rendered`, not `frames`: the latter is the frame-strip
				// response format's array of PNGs, and reporting its length as a
				// duration would be a number that means nothing here.
				frames: rendered?.frames_rendered ?? undefined,
				fps: rendered?.fps ?? fps,
				seconds:
					rendered?.frames_rendered && rendered?.fps
						? Math.round((rendered.frames_rendered / rendered.fps) * 10) / 10
						: undefined,
				elapsed_seconds: Math.round((Date.now() - started) / 100) / 10,
				continued: !useKeyframes && call.continuePrevious ? true : undefined,
				keyframes_used: useKeyframes ? resolvedKeyframes.keyframes.length : undefined,
				references_used: useReferences ? resolvedReferences.references.length : undefined,
				// A keyframe the model named and did not get is the difference
				// between the clip it asked for and the clip it got, so it is
				// told in words rather than left to infer from the pixels.
				...(resolvedKeyframes.warnings.length
					? { keyframe_warnings: resolvedKeyframes.warnings }
					: {}),
				...(resolvedReferences.warnings.length
					? { reference_warnings: resolvedReferences.warnings }
					: {}),
				// What the server had to do to the device to run this, when there
				// was anything to say. The chat is the only surface the user is
				// looking at, so a note that stops at the HTTP body is unread.
				...(note ? { device_note: note } : {}),
				note:
					'The clip is already displayed to the user. Acknowledge it in one short sentence; ' +
					'do not describe its contents. To extend it, call this tool again with ' +
					'continue_previous.'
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
