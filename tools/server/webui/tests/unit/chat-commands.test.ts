import { describe, expect, it } from 'vitest';
import { chatCommandHelp, parseChatCommand } from '../../src/lib/services/chat-commands';

describe('parseChatCommand', () => {
	it('reads a command and its argument', () => {
		expect(parseChatCommand('/compact')).toEqual({ name: 'compact', argument: '' });
		expect(parseChatCommand('  /compact now  ')).toEqual({ name: 'compact', argument: 'now' });
		expect(parseChatCommand('/COMPACT')).toEqual({ name: 'compact', argument: '' });
		expect(parseChatCommand('/compress')).toEqual({ name: 'compact', argument: '' });
		expect(parseChatCommand('/help')).toEqual({ name: 'help', argument: '' });
	});

	it('sends anything it does not recognise as an ordinary message', () => {
		// Refusing to send `/thing` would be worse than sending it.
		expect(parseChatCommand('/thing')).toBeNull();
		expect(parseChatCommand('draw me a /compact picture')).toBeNull();
		expect(parseChatCommand('')).toBeNull();
		expect(parseChatCommand('/')).toBeNull();
		expect(parseChatCommand('//compact')).toBeNull();
	});

	it('lists every command in the help it prints', () => {
		const help = chatCommandHelp();
		expect(help).toContain('/compact');
		expect(help).toContain('/help');
	});
});
