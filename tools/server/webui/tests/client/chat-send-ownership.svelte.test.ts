import { afterEach, describe, expect, it, vi } from 'vitest';
import { chatStore } from '$lib/stores/chat.svelte';
import { conversationsStore } from '$lib/stores/conversations.svelte';
import { DatabaseService, ChatService } from '$lib/services';
vi.mock('$app/navigation', () => ({
	goto: vi.fn(),
	afterNavigate: vi.fn(),
	replaceState: vi.fn()
}));
const conversation = (id: string): DatabaseConversation => ({
	id,
	name: id,
	currNode: 'root',
	lastModified: 0
});
const message = (convId: string): DatabaseMessage => ({
	id: 'user',
	convId,
	type: 'text',
	role: 'user',
	content: 'hello',
	parent: 'root',
	timestamp: 0,
	thinking: '',
	children: []
});
afterEach(() => {
	vi.restoreAllMocks();
	conversationsStore.activeConversation = null;
	conversationsStore.activeMessages = [];
});
describe('send ownership at database boundaries', () => {
	it('keeps a delayed stored user message out of a newly active conversation', async () => {
		conversationsStore.activeConversation = conversation('owner');
		conversationsStore.activeMessages = [message('owner')];
		const branch = vi.spyOn(DatabaseService, 'createMessageBranch').mockImplementation(async () => {
			conversationsStore.activeConversation = conversation('other');
			conversationsStore.activeMessages = [];
			return message('owner');
		});
		const node = vi.spyOn(DatabaseService, 'updateCurrentNode').mockResolvedValue(undefined);
		const stream = vi.spyOn(ChatService, 'sendMessage');
		const accepted = vi.fn();
		await chatStore.sendMessage('hello', undefined, accepted);
		expect(accepted).toHaveBeenCalledWith('owner');
		expect(branch).toHaveBeenCalledTimes(1);
		expect(node).toHaveBeenCalledWith('owner', 'user');
		expect(conversationsStore.activeMessages).toEqual([]);
		expect(conversationsStore.activeConversation.currNode).toBe('root');
		expect(stream).not.toHaveBeenCalled();
	});
	it('does not acknowledge a message that failed before persistence', async () => {
		conversationsStore.activeConversation = conversation('before');
		conversationsStore.activeMessages = [message('before')];
		vi.spyOn(DatabaseService, 'createMessageBranch').mockRejectedValue(
			new Error('storage failure')
		);
		vi.spyOn(console, 'error').mockImplementation(() => {});
		const accepted = vi.fn();
		await chatStore.sendMessage('hello', undefined, accepted);
		expect(accepted).not.toHaveBeenCalled();
	});
	it('acknowledges the persisted user record even if later node metadata fails', async () => {
		conversationsStore.activeConversation = conversation('metadata');
		conversationsStore.activeMessages = [{ ...message('metadata'), id: 'previous' }];
		vi.spyOn(DatabaseService, 'createMessageBranch').mockResolvedValue(message('metadata'));
		vi.spyOn(DatabaseService, 'updateCurrentNode').mockRejectedValue(new Error('metadata failed'));
		vi.spyOn(console, 'error').mockImplementation(() => {});
		const accepted = vi.fn();
		await chatStore.sendMessage('hello', undefined, accepted);
		expect(accepted).toHaveBeenCalledOnce();
		expect(accepted).toHaveBeenCalledWith('metadata');
		expect(
			conversationsStore.activeMessages.some((m) => m.id === 'user' && m.convId === 'metadata')
		).toBe(true);
	});
	it('does not create an assistant in another conversation after acknowledgement yields', async () => {
		conversationsStore.activeConversation = conversation('first');
		conversationsStore.activeMessages = [message('first')];
		const branch = vi
			.spyOn(DatabaseService, 'createMessageBranch')
			.mockResolvedValue(message('first'));
		vi.spyOn(DatabaseService, 'updateCurrentNode').mockResolvedValue(undefined);
		await chatStore.sendMessage('hello', undefined, async () => {
			conversationsStore.activeConversation = conversation('second');
			conversationsStore.activeMessages = [];
		});
		expect(branch).toHaveBeenCalledTimes(1);
		expect(conversationsStore.activeMessages).toEqual([]);
	});
});
