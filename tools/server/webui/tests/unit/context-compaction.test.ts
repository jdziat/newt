import { describe, expect, it } from 'vitest';
import {
	estimateConversationTokens,
	estimateMessageTokens,
	planCompaction,
	IMAGE_TOKEN_COST,
	type CompactableMessage
} from '../../src/lib/utils/context-compaction';
import { AttachmentType } from '../../src/lib/enums';

const msg = (role: string, content: string, extra?: unknown[]): CompactableMessage =>
	({ role, content, ...(extra ? { extra } : {}) }) as unknown as CompactableMessage;

const image = { type: AttachmentType.IMAGE, name: 'a.png', base64Url: 'data:image/png;base64,AA' };

const words = (n: number) => 'word '.repeat(n);

describe('planCompaction', () => {
	it('leaves a short conversation alone', () => {
		const messages = [msg('system', 'be nice'), msg('user', 'hi'), msg('assistant', 'hello')];
		const plan = planCompaction(messages, { nCtx: 8192 });
		expect(plan.needed).toBe(false);
		expect(plan.summarize).toHaveLength(0);
		expect(plan.keep).toEqual(messages);
	});

	it('summarizes the oldest turns and pins the system message and the tail', () => {
		const messages = [
			msg('system', 'be nice'),
			...Array.from({ length: 30 }, (_, i) =>
				msg(i % 2 === 0 ? 'user' : 'assistant', `${i} ${words(200)}`)
			)
		];
		const plan = planCompaction(messages, { nCtx: 4096, keepTailMessages: 6 });
		expect(plan.needed).toBe(true);
		expect(plan.keep[0]).toBe(messages[0]);
		expect(plan.keep).toHaveLength(7);
		expect(plan.keep.at(-1)).toBe(messages.at(-1));
		expect(plan.summarize).toHaveLength(24);
		// Nothing is lost: every message is on exactly one side.
		expect(plan.summarize.length + plan.keep.length).toBe(messages.length);
	});

	it('never splits a tool call from its result', () => {
		// The cut would otherwise land between the call and its result.
		const body: CompactableMessage[] = [
			...Array.from({ length: 10 }, (_, i) => msg('user', `${i} ${words(300)}`)),
			{ role: 'assistant', content: '', tool_calls: [{ id: 'c1' }] } as unknown as CompactableMessage,
			{ role: 'tool', tool_call_id: 'c1', content: 'rendered' } as unknown as CompactableMessage,
			...Array.from({ length: 4 }, (_, i) => msg('assistant', `tail ${i}`))
		];
		const plan = planCompaction(body, { nCtx: 2048, keepTailMessages: 5 });
		expect(plan.needed).toBe(true);
		const hasCall = plan.keep.some((m) => 'tool_calls' in (m as object));
		const hasResult = plan.keep.some((m) => (m as { role?: string }).role === 'tool');
		expect(hasCall).toBe(hasResult);
		// And the same on the summarize side.
		const sCall = plan.summarize.some((m) => 'tool_calls' in (m as object));
		const sResult = plan.summarize.some((m) => (m as { role?: string }).role === 'tool');
		expect(sCall).toBe(sResult);
	});

	it('charges for images, so a gallery of generated pictures compacts', () => {
		const withImages = Array.from({ length: 6 }, () => msg('assistant', 'here', [image]));
		const withoutImages = Array.from({ length: 6 }, () => msg('assistant', 'here'));
		const opts = { nCtx: 8192, keepTailMessages: 2, reserveTokens: 512 };

		expect(planCompaction(withoutImages, opts).needed).toBe(false);
		expect(planCompaction(withImages, opts).needed).toBe(true);
		expect(estimateMessageTokens(msg('assistant', 'here', [image]))).toBeGreaterThan(
			IMAGE_TOKEN_COST
		);
	});

	it('reports overflow instead of silently dropping the pinned tail', () => {
		const huge = Array.from({ length: 8 }, () => msg('user', words(2000)));
		const plan = planCompaction(huge, { nCtx: 2048, keepTailMessages: 6 });
		expect(plan.overflow).toBe(true);
	});

	it('estimates a conversation as the sum of its messages', () => {
		const messages = [msg('user', words(10)), msg('assistant', words(20))];
		expect(estimateConversationTokens(messages)).toBe(
			messages.reduce((t, m) => t + estimateMessageTokens(m), 0)
		);
	});
});
