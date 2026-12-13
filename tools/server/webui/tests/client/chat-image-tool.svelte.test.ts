import { describe, it, expect, vi, beforeEach } from 'vitest';

// "DRAW ME A FOX" MUST COME BACK AS A FOX, IN THE CHAT.
//
// 2026-09-15: the chat model can call tools and the server can render images,
// but nothing joined the two -- the UI parsed `tool_calls` only to draw a badge
// and never ran anything. This pins the whole join:
//
//   1. the tool is offered ONLY when the host has an image model configured
//      (GET /v1/settings `image_model`). Offer it without one and the model
//      promises a picture this host cannot render.
//   2. a `generate_image` call actually runs a render, with the configured
//      model and adapter -- not the image screen's last selection.
//   3. the PNG lands on the ASSISTANT'S OWN message as an image attachment, so
//      it renders in the transcript and survives a reload.
//   4. a follow-up turn replays the assistant/tool pair so the model can
//      acknowledge it, carrying the tool definitions AND `tool_choice: 'none'`.
//      Observed with Gemma-4-26B: drop `tools` from that turn and gemma-4-26B
//      answers with a hallucinated `{"action": "dalle.text2im"}` block instead
//      of acknowledging; `tool_choice: 'none'` is both the fix and what bounds
//      this at one render per turn.
//   5. a refused render still reaches the user: the server's own message is
//      handed to the model as the tool result.
//
// THE BITE: drop the tools wiring and case 1 fails; drop the executor and 2
// fails; drop the attachment and 3 fails; drop `tool_choice: 'none'` from the
// follow-up and 4 fails; swallow the error and 5 fails.

const settings = {
	default_model: 'chat-model',
	image_model: null as string | null,
	image_lora: null as string | null,
	image_lora_scale: 1
};

// Every /v1/chat/completions body this test saw, in order.
const sent: Record<string, unknown>[] = [];
// Queue of assistant turns the fake server hands back, in order.
let turns: { content: string; tool_calls?: unknown[] }[] = [];

const generate = vi.fn(async (params: Record<string, unknown>) => {
	generate.mock.calls.length; // touched so the mock is not optimised away
	if (params.prompt === 'BOOM') throw new Error('Image dimensions 99999x99999 exceed the maximum supported size');
	if (params.prompt === 'WARN') {
		return {
			created: 1,
			data: [{ b64_json: 'UE5HZmFrZQ==' }],
			warnings: [
				{
					code: 'lora_in_context_without_reference',
					message:
						"In-context adapter 'krea2-identity-edit-r128.gguf' is merged on a request that carries no reference image, so only its weight merge is in effect. The image was rendered as asked."
				}
			]
		};
	}
	return { created: 1, data: [{ b64_json: 'UE5HZmFrZQ==' }] };
});

vi.mock('$lib/stores/image-generation.svelte', () => ({
	imageStore: {
		get error() {
			return null;
		},
		get isGenerating() {
			return false;
		},
		generate: (p: Record<string, unknown>) => generate(p)
	}
}));

const { buildImageTool, parseImageToolCall, runImageToolCall, IMAGE_TOOL_NAME } = await import(
	'$lib/services/image-tool'
);

function sse(turn: { content: string; tool_calls?: unknown[] }): string {
	const frames: string[] = [];
	if (turn.tool_calls) {
		frames.push(
			`data: ${JSON.stringify({ choices: [{ delta: { tool_calls: turn.tool_calls } }], model: 'chat-model' })}`
		);
	}
	if (turn.content) {
		frames.push(
			`data: ${JSON.stringify({ choices: [{ delta: { content: turn.content } }], model: 'chat-model' })}`
		);
	}
	frames.push('data: [DONE]');
	return frames.join('\n\n') + '\n\n';
}

beforeEach(() => {
	sent.length = 0;
	turns = [];
	generate.mockClear();
	settings.image_model = null;
	settings.image_lora = null;
	settings.image_lora_scale = 1;
	vi.stubGlobal(
		'fetch',
		vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
			const url = String(input);
			if (url.includes('/v1/settings') && init?.method === 'POST') {
				Object.assign(settings, JSON.parse(String(init.body)));
				return new Response(JSON.stringify(settings), { status: 200 });
			}
			if (url.includes('/v1/settings')) {
				return new Response(JSON.stringify(settings), { status: 200 });
			}
			if (url.includes('/v1/chat/completions')) {
				const body = JSON.parse(String(init?.body));
				sent.push(body);
				const turn = turns.shift() ?? { content: 'ok' };
				// The UI always asks for stream:true, so the fake server must
				// speak SSE. A JSON body here would leave onComplete uncalled
				// and the test would "pass" by never reaching its assertions.
				return new Response(sse(turn), {
					status: 200,
					headers: { 'Content-Type': 'text/event-stream' }
				});
			}
			return new Response('{}', { status: 200 });
		})
	);
});

describe('the chat image tool', () => {
	it('(1) is offered only when the host has an image model configured', async () => {
		const { modelsStore } = await import('$lib/stores/models.svelte');

		modelsStore.imageToolModel = null;
		const { chatStore } = await import('$lib/stores/chat.svelte');
		// getApiOptions is private; the tool list is what it publishes.
		const optionsWithout = (chatStore as unknown as { getApiOptions(): Record<string, unknown> })
			.getApiOptions()
			.tools;
		expect(optionsWithout, 'no image model must mean no tool').toBeUndefined();

		modelsStore.imageToolModel = 'krea2-turbo-q8_0.gguf';
		const optionsWith = (chatStore as unknown as { getApiOptions(): Record<string, unknown> })
			.getApiOptions().tools as { function: { name: string } }[];
		expect(optionsWith).toHaveLength(1);
		expect(optionsWith[0].function.name).toBe(IMAGE_TOOL_NAME);
		modelsStore.imageToolModel = null;
	});

	it('(1b) reads image_model off /v1/settings and writes it back', async () => {
		const { modelsStore } = await import('$lib/stores/models.svelte');
		const { serverStore } = await import('$lib/stores/server.svelte');
		const { ServerRole } = await import('$lib/enums');
		serverStore.role = ServerRole.ROUTER;
		settings.image_model = 'krea2-turbo-q8_0.gguf';
		settings.image_lora = 'krea2-lora-neondrip.gguf';
		settings.image_lora_scale = 0.8;

		await modelsStore.fetchRouterSettings();
		expect(modelsStore.imageToolModel).toBe('krea2-turbo-q8_0.gguf');
		expect(modelsStore.imageToolLora).toBe('krea2-lora-neondrip.gguf');
		expect(modelsStore.imageToolLoraScale).toBe(0.8);

		await modelsStore.setImageToolModel(null);
		expect(settings.image_model, 'the picker must persist through POST /v1/settings').toBeNull();
		expect(modelsStore.imageToolModel).toBeNull();
	});

	it('(2) parses a call and renders it with the CONFIGURED model and adapter', async () => {
		const call = parseImageToolCall(
			JSON.stringify([
				{
					id: 'call_1',
					type: 'function',
					function: {
						name: IMAGE_TOOL_NAME,
						arguments: JSON.stringify({ prompt: 'a red fox in snow', size: '1024x1024' })
					}
				}
			])
		);
		expect(call).toEqual({ id: 'call_1', prompt: 'a red fox in snow', size: '1024x1024' });

		const result = await runImageToolCall(call!, {
			model: 'krea2-turbo-q8_0.gguf',
			lora: 'krea2-lora-neondrip.gguf',
			scale: 0.8
		});

		expect(generate).toHaveBeenCalledWith(
			expect.objectContaining({
				prompt: 'a red fox in snow',
				size: '1024x1024',
				model: 'krea2-turbo-q8_0.gguf',
				lora: { name: 'krea2-lora-neondrip.gguf', scale: 0.8 },
				stream: true
			})
		);
		expect(result.imageDataUrl).toBe('data:image/png;base64,UE5HZmFrZQ==');
		expect(JSON.parse(result.toolContent).status).toBe('ok');
		expect(
			result.toolContent.includes('UE5HZmFrZQ=='),
			'the PNG must NOT be fed back into the chat context'
		).toBe(false);
	});

	it('(5) hands the server’s own refusal back as the tool result', async () => {
		const result = await runImageToolCall(
			{ id: 'call_x', prompt: 'BOOM' },
			{ model: 'krea2-turbo-q8_0.gguf' }
		);
		expect(result.imageDataUrl).toBeUndefined();
		const parsed = JSON.parse(result.toolContent);
		expect(parsed.status).toBe('error');
		expect(parsed.error).toContain('exceed the maximum supported size');
	});

	// (6) A RENDER CAN SUCCEED AND STILL NOT BE WHAT THE USER MEANT.
	//
	// The server answers 200 with a `warnings` array when a setting did not mean
	// what the caller thought -- an in-context adapter merged with no reference
	// to read, a cfg_scale a distilled checkpoint discards. The chat surface
	// shows the user the PNG and the model's sentence and nothing else, so a
	// warning that stops at the HTTP response is a warning nobody ever sees.
	// It has to reach the MODEL, which is the only thing that writes into the
	// reply the user reads.
	//
	// THE BITE: the assertions below fail if the relay is dropped, and the last
	// two fail if it is done the lazy way -- pasting codes the model would read
	// out as jargon, or leaving the do-not-elaborate note that tells the model
	// to say nothing beyond one sentence.
	it('(6) relays the server’s warnings into the tool result', async () => {
		const result = await runImageToolCall(
			{ id: 'call_w', prompt: 'WARN' },
			{ model: 'krea2-turbo-q8_0.gguf', lora: 'krea2-identity-edit-r128.gguf', scale: 1 }
		);
		expect(result.imageDataUrl, 'the render succeeded: the image still reaches the user').toBe(
			'data:image/png;base64,UE5HZmFrZQ=='
		);
		const parsed = JSON.parse(result.toolContent);
		expect(parsed.status, 'a warning is not a failure').toBe('ok');
		expect(parsed.warnings, 'the model must be told what the server said').toEqual([
			expect.stringContaining('carries no reference image')
		]);
		expect(
			JSON.stringify(parsed).includes('lora_in_context_without_reference'),
			'the model gets the sentence, not the machine code'
		).toBe(false);
		expect(
			parsed.note,
			'the default note tells the model to add nothing; with a warning it must pass it on'
		).toMatch(/warning/i);
	});

	it('(6b) says nothing extra when the server had no warning', async () => {
		const result = await runImageToolCall(
			{ id: 'call_q', prompt: 'a quiet fox' },
			{ model: 'krea2-turbo-q8_0.gguf' }
		);
		const parsed = JSON.parse(result.toolContent);
		expect(parsed.warnings, 'no invented warnings on a clean render').toBeUndefined();
		expect(parsed.note).toMatch(/do not describe/i);
	});

	it('(2b) refuses a malformed call rather than rendering a blank prompt', () => {
		expect(parseImageToolCall('')).toBeNull();
		expect(parseImageToolCall('not json')).toBeNull();
		expect(
			parseImageToolCall(
				JSON.stringify([{ id: 'a', function: { name: 'something_else', arguments: '{}' } }])
			)
		).toBeNull();
		expect(
			parseImageToolCall(
				JSON.stringify([{ id: 'a', function: { name: IMAGE_TOOL_NAME, arguments: '{"prompt":"  "}' } }])
			)
		).toBeNull();
	});

	it("(3)(4) attaches the PNG to the assistant message and replays the pair with tool_choice 'none'", async () => {
		const { modelsStore } = await import('$lib/stores/models.svelte');
		const { chatStore } = await import('$lib/stores/chat.svelte');
		const { conversationsStore } = await import('$lib/stores/conversations.svelte');
		const { DatabaseService } = await import('$lib/services');

		modelsStore.imageToolModel = 'krea2-turbo-q8_0.gguf';
		modelsStore.imageToolLora = null;

		const assistantMessage = {
			id: 'asst-1',
			convId: 'conv-1',
			role: 'assistant',
			type: 'text',
			content: '',
			timestamp: 1,
			parent: 'user-1',
			children: []
		};
		const updates: Record<string, unknown>[] = [];
		vi.spyOn(DatabaseService, 'updateMessage').mockImplementation(async (_id, data) => {
			updates.push(data as Record<string, unknown>);
			return undefined as never;
		});
		vi.spyOn(conversationsStore, 'findMessageIndex').mockReturnValue(0);
		vi.spyOn(conversationsStore, 'updateMessageAtIndex').mockImplementation(() => {});

		turns = [{ content: 'Here is the fox you asked for.' }];

		const toolCallsJson = JSON.stringify([
			{
				id: 'call_1',
				type: 'function',
				function: { name: IMAGE_TOOL_NAME, arguments: JSON.stringify({ prompt: 'a red fox' }) }
			}
		]);

		await (
			chatStore as unknown as {
				runImageTool(
					call: unknown,
					prior: unknown[],
					msg: unknown,
					json: string,
					existing: string
				): Promise<void>;
			}
		).runImageTool(
			parseImageToolCall(toolCallsJson)!,
			[{ role: 'user', content: 'draw me a fox' }],
			assistantMessage,
			toolCallsJson,
			''
		);

		// (3) the image is on the assistant's own message, as an image extra
		const withExtra = updates.find((u) => 'extra' in u);
		expect(withExtra, 'the rendered PNG must be attached to the assistant message').toBeTruthy();
		const extra = (withExtra!.extra as { type: string; base64Url: string }[])[0];
		expect(extra.type).toBe('IMAGE'); // AttachmentType.IMAGE -- the shape ChatAttachmentsList renders
		expect(extra.base64Url).toBe('data:image/png;base64,UE5HZmFrZQ==');

		// (4) the follow-up replays the assistant/tool pair, and offers no tools
		expect(sent).toHaveLength(1);
		const followUp = sent[0] as {
			tools?: unknown[];
			tool_choice?: string;
			messages: { role: string; tool_calls?: unknown[]; tool_call_id?: string; content: string }[];
		};
		expect(
			followUp.tools,
			'gemma-4 needs the definitions present in the turn that shows it the result'
		).toHaveLength(1);
		expect(
			followUp.tool_choice,
			'without tool_choice none, gemma-4 emits a hallucinated dalle.text2im block'
		).toBe('none');
		const roles = followUp.messages.map((m) => m.role);
		expect(roles).toEqual(['user', 'assistant', 'tool']);
		expect(followUp.messages[1].tool_calls, 'the tool result needs the call it answers').toBeTruthy();
		expect(followUp.messages[2].tool_call_id).toBe('call_1');
		expect(JSON.parse(followUp.messages[2].content).status).toBe('ok');

		// the model's acknowledgement becomes the message's text
		const withContent = updates.filter((u) => 'content' in u).pop();
		expect(withContent!.content).toBe('Here is the fox you asked for.');

		modelsStore.imageToolModel = null;
		vi.restoreAllMocks();
	});

	it('the tool description tells the model it is a diffusion prompt', () => {
		const tool = buildImageTool();
		expect(tool.function.name).toBe(IMAGE_TOOL_NAME);
		const props = tool.function.parameters.properties as Record<string, { description: string }>;
		expect(props.prompt.description).toMatch(/diffusion prompt/i);
		expect(tool.function.parameters.required).toEqual(['prompt']);
	});
});
