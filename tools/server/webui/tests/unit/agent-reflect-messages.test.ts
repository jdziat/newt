import { describe, expect, it } from 'vitest';
import {
	JUDGE_PROMPT_BLIND,
	JUDGE_PROMPT_VISION,
	buildReflectMessages,
	type AgentToolResult
} from '../../src/lib/services/agent-loop';

/**
 * THE MODEL HAD NEVER SEEN ITS OWN PICTURE.
 *
 * The old follow-up sent `prior + {assistant,tool_calls} + {tool}`, where
 * `prior` is the transcript BEFORE the assistant message the PNG was attached
 * to (chat.svelte.ts:742-746 against :719-726). The artifact was not in the
 * request, so "look at what you made" was never possible. These pin that it is
 * now, and that a model which cannot see is told so instead of being handed
 * nothing.
 */
const CALL = { id: 'call-1' };
const TOOL_CALLS = '[{"id":"call-1","type":"function","function":{"name":"generate_image"}}]';
const PNG = 'data:image/png;base64,AAAA';

const rendered: AgentToolResult = {
	toolContent: JSON.stringify({ status: 'ok' }),
	artifactDataUrl: PNG,
	toolName: 'generate_image'
};
const nothing: AgentToolResult = {
	toolContent: JSON.stringify({ status: 'error', error: 'refused' }),
	toolName: 'generate_image'
};

const parts = (m: unknown) => {
	const content = (m as { content?: unknown }).content;
	return Array.isArray(content) ? (content as { type: string; text?: string }[]) : [];
};

describe('buildReflectMessages', () => {
	it('shows the artifact to a model that can see', () => {
		const msgs = buildReflectMessages([], CALL, rendered, TOOL_CALLS, { images: true });
		const last = msgs[msgs.length - 1] as { role: string };
		expect(last.role).toBe('user');
		const images = parts(last).filter((p) => p.type === 'image_url');
		expect(images).toHaveLength(1);
		expect(JSON.stringify(last)).toContain(PNG);
		expect(parts(last)[0].text).toBe(JUDGE_PROMPT_VISION);
	});

	it('keeps the assistant and tool pair, in order', () => {
		// chat.ts rejects a tool result with no call to answer, so the pair is
		// not optional.
		const msgs = buildReflectMessages([], CALL, rendered, TOOL_CALLS, { images: true });
		const roles = msgs.map((m) => (m as { role: string }).role);
		expect(roles).toEqual(['assistant', 'tool', 'user']);
		expect((msgs[1] as { tool_call_id: string }).tool_call_id).toBe('call-1');
	});

	it('sends no image to a model that cannot see, and says so', () => {
		const msgs = buildReflectMessages([], CALL, rendered, TOOL_CALLS, { images: false });
		const last = msgs[msgs.length - 1];
		expect(parts(last).filter((p) => p.type === 'image_url')).toHaveLength(0);
		expect(parts(last)[0].text).toBe(JUDGE_PROMPT_BLIND);
		expect(JSON.stringify(msgs)).not.toContain(PNG);
	});

	it('sends no image when nothing was rendered', () => {
		const msgs = buildReflectMessages([], CALL, nothing, TOOL_CALLS, { images: true });
		const last = msgs[msgs.length - 1];
		expect(parts(last).filter((p) => p.type === 'image_url')).toHaveLength(0);
		expect(parts(last)[0].text).toBe(JUDGE_PROMPT_BLIND);
	});

	it('keeps the prior transcript ahead of the pair', () => {
		const prior = [{ role: 'user', content: 'draw a fox' }] as never[];
		const msgs = buildReflectMessages(prior, CALL, rendered, TOOL_CALLS, { images: true });
		expect(msgs).toHaveLength(4);
		expect((msgs[0] as { content: string }).content).toBe('draw a fox');
	});
});

describe('when the model had nowhere to put its goal', () => {
	it('asks for the goal block on the reflect turn', async () => {
		const { buildReflectMessages, GOAL_PROMPT_SUFFIX } = await import(
			'../../src/lib/services/agent-loop'
		);
		const msgs = buildReflectMessages([], CALL, rendered, TOOL_CALLS, { images: true }, true);
		const text = JSON.stringify(msgs[msgs.length - 1]);
		expect(text).toContain('agent-report');
		expect(text).toContain('goal');
		expect(GOAL_PROMPT_SUFFIX).toContain('criterion');
	});

	it('does not ask again once the goal is set', async () => {
		const { buildReflectMessages } = await import('../../src/lib/services/agent-loop');
		const msgs = buildReflectMessages([], CALL, rendered, TOOL_CALLS, { images: true }, false);
		expect(JSON.stringify(msgs[msgs.length - 1])).not.toContain('not said what');
	});
});
