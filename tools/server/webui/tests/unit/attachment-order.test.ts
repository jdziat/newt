import { describe, it, expect } from 'vitest';
import { getAttachmentDisplayItems } from '$lib/utils/attachment-display';
import { AttachmentType } from '$lib/enums';

const png = (name: string) =>
	({ type: AttachmentType.IMAGE, name, base64Url: `data:image/png;base64,${name}` }) as never;

/**
 * AN AGENT TURN THAT RENDERS THREE TIMES TELLS A STORY IN ORDER.
 *
 * The composer's pending uploads read newest-first, which is right for a stack
 * you are still adding to. An assistant message is the opposite: its pictures
 * are attempts one, two and three, and the checklist's pips and the model's
 * prose both read left to right.
 */
describe('getAttachmentDisplayItems ordering', () => {
	it('keeps pending uploads newest-first', () => {
		const items = getAttachmentDisplayItems({
			uploadedFiles: [
				{ id: 'a', name: 'a.png', size: 1, type: 'image/png' },
				{ id: 'b', name: 'b.png', size: 1, type: 'image/png' }
			] as never
		});
		expect(items.map((i) => i.name)).toEqual(['b.png', 'a.png']);
	});

	it('keeps an assistant message chronological when asked', () => {
		const items = getAttachmentDisplayItems({
			attachments: [png('attempt-1'), png('attempt-2'), png('attempt-3')],
			order: 'oldest-first'
		});
		expect(items.map((i) => i.name)).toEqual(['attempt-1', 'attempt-2', 'attempt-3']);
	});

	it('still points each item at its own stored attachment', () => {
		const items = getAttachmentDisplayItems({
			attachments: [png('attempt-1'), png('attempt-2')],
			order: 'oldest-first'
		});
		for (const item of items) {
			expect(item.attachment?.name).toBe(item.name);
		}
	});

	it('defaults to the old newest-first order', () => {
		const items = getAttachmentDisplayItems({
			attachments: [png('one'), png('two')]
		});
		expect(items.map((i) => i.name)).toEqual(['two', 'one']);
	});
});
