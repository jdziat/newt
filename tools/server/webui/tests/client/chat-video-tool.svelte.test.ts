import { describe, it, expect, vi } from 'vitest';

// "NOW ANIMATE IT" MUST REACH THE VIDEO RENDERER, IN THE CHAT.
//
// The chat could already draw (generate_image). It could not move: a user who
// asked for a clip got a sentence describing one. This pins the video half and
// the join between them, which is the whole chat -> image -> video pipeline:
//
//   1. the tool is offered ONLY when the host has a video model configured
//      (GET /v1/settings `video_model`), on the same rule as the image tool.
//   2. `seconds` becomes a frame count LTX-2.5 will accept. Its rule is
//      1 + 8k frames; 5 s at 24 fps is 120, which it REFUSES. A tool that
//      passes the arithmetic straight through produces a 400 for the most
//      ordinary request there is.
//   3. `animate_last_image` renders from the PNG the image tool just made, so
//      the two tools compose into one pipeline instead of two islands.
//   4. `continue_previous` sends `continue: true` and NO image, which is what
//      the server's 400 demands, and is how a clip longer than one request
//      gets made.
//   5. a refused render reaches the user: the server's own message comes back
//      as the tool result.

const generate = vi.fn(async (params: Record<string, unknown>) => {
	if (params.prompt === 'BOOM') throw new Error("'frames' must be between 1 and 2881");
	return { created: 1, data: [{ b64_json: 'bXA0ZmFrZQ==' }] };
});

vi.mock('$lib/stores/video-generation.svelte', () => ({
	videoStore: {
		get error() {
			return null;
		},
		generate: (p: Record<string, unknown>) => generate(p)
	}
}));

const { buildVideoTool, parseVideoToolCall, runVideoToolCall, framesForSeconds, VIDEO_TOOL_NAME } =
	await import('$lib/services/video-tool');

describe('the chat video tool', () => {
	it('(2) turns seconds into a frame count LTX-2.5 accepts', () => {
		// 1 + 8k only. The naive 5 s * 24 = 120 is NOT of that form and the
		// server refuses it, so this is the assertion that would have caught the
		// most ordinary request in the feature failing.
		for (const seconds of [1, 2, 3, 5, 8, 10]) {
			const f = framesForSeconds(seconds, 24);
			expect((f - 1) % 8, `${seconds}s -> ${f} frames is not 1+8k`).toBe(0);
			expect(f).toBeGreaterThan(1);
		}
		expect(framesForSeconds(5, 24)).toBe(121);
		// and it must not silently exceed the one-request ceiling
		expect(framesForSeconds(1000, 24)).toBeLessThanOrEqual(2881);
	});

	it('(1) describes itself as a video tool with a diffusion prompt', () => {
		const tool = buildVideoTool();
		expect(tool.function.name).toBe(VIDEO_TOOL_NAME);
		const props = tool.function.parameters.properties as Record<string, { description: string }>;
		expect(props.prompt.description).toMatch(/camera|shot|motion/i);
		expect(Object.keys(props)).toContain('animate_last_image');
		expect(Object.keys(props)).toContain('continue_previous');
		expect(tool.function.parameters.required).toEqual(['prompt']);
	});

	it('(3) animates the image the chat just rendered', async () => {
		generate.mockClear();
		const call = parseVideoToolCall(
			JSON.stringify([
				{
					id: 'call_v',
					function: {
						name: VIDEO_TOOL_NAME,
						arguments: JSON.stringify({ prompt: 'the fox walks', animate_last_image: true })
					}
				}
			])
		);
		expect(call).not.toBeNull();
		const result = await runVideoToolCall(call!, {
			model: 'LTX-2.5-Distilled-Q8_0.gguf',
			lastImageB64: 'UE5HZmFrZQ=='
		});
		const sent = generate.mock.calls[0][0];
		expect(sent.image, 'the rendered PNG must condition the clip').toBe('UE5HZmFrZQ==');
		expect(sent.continue, 'an image and continue cannot both be sent').toBeFalsy();
		expect(result.videoDataUrl).toBe('data:video/mp4;base64,bXA0ZmFrZQ==');
		expect(
			result.toolContent.includes('bXA0ZmFrZQ=='),
			'the clip must NOT be fed back into the chat context'
		).toBe(false);
	});

	it('(3b) asking to animate with no image rendered yet says so instead of guessing', async () => {
		generate.mockClear();
		const result = await runVideoToolCall(
			{ id: 'c', prompt: 'the fox walks', animateLastImage: true },
			{ model: 'LTX-2.5-Distilled-Q8_0.gguf' }
		);
		expect(generate).not.toHaveBeenCalled();
		const parsed = JSON.parse(result.toolContent);
		expect(parsed.status).toBe('error');
		expect(parsed.error).toMatch(/image/i);
	});

	it('(4) continues the previous clip with no image attached', async () => {
		generate.mockClear();
		await runVideoToolCall(
			{ id: 'c', prompt: 'she keeps walking', continuePrevious: true },
			{ model: 'LTX-2.5-Distilled-Q8_0.gguf', lastImageB64: 'UE5HZmFrZQ==' }
		);
		const sent = generate.mock.calls[0][0];
		expect(sent.continue, 'continue_previous must reach the server').toBe(true);
		expect(
			sent.image,
			"the server refuses 'continue' with an image: frame 0 is the previous clip's tail"
		).toBeUndefined();
	});

	it('(4b) sends resolved subjects alongside keyframes or an image', async () => {
		generate.mockClear();
		await runVideoToolCall(
			{ id: 'c', prompt: 'the fox walks', references: ['wide', 'nonesuch'] },
			{
				model: 'LTX-2.5-Distilled-Q8_0.gguf',
				rendered: [
					{ label: 'wide', dataUrl: 'data:image/png;base64,UE5Hd2lkZQ==' },
					{ label: 'close', dataUrl: 'data:image/png;base64,UE5HY2xvc2U=' }
				]
			}
		);
		const sent = generate.mock.calls[0][0];
		expect(sent.references, 'resolved subjects ride on the render request').toEqual([
			'UE5Hd2lkZQ=='
		]);
		expect(sent.keyframes).toBeUndefined();
	});

	it('(4c) describes subjects to the model in the tool schema', () => {
		const tool = buildVideoTool();
		const props = tool.function.parameters.properties as Record<string, { description: string }>;
		expect(Object.keys(props)).toContain('references');
		expect(props.references.description).toMatch(/SUBJECTS/i);
	});

	it('(5) hands the server’s own refusal back as the tool result', async () => {
		const result = await runVideoToolCall(
			{ id: 'c', prompt: 'BOOM' },
			{ model: 'LTX-2.5-Distilled-Q8_0.gguf' }
		);
		expect(result.videoDataUrl).toBeUndefined();
		const parsed = JSON.parse(result.toolContent);
		expect(parsed.status).toBe('error');
		expect(parsed.error).toContain('2881');
	});
});
