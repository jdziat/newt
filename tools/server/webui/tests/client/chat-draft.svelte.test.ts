import Dexie from 'dexie';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import ChatForm from './components/ChatFormTestWrapper.svelte';
import '../../src/app.css';
import {
	ChatDraft,
	chatDraftDB,
	getChatDraft,
	moveNewChatDraft
} from '$lib/services/chat-draft.svelte';
import { serverStore } from '$lib/stores/server.svelte';
import { modelsStore } from '$lib/stores/models.svelte';
import { ServerRole } from '$lib/enums';
vi.mock('$app/navigation', () => ({
	afterNavigate: vi.fn(),
	beforeNavigate: vi.fn(),
	goto: vi.fn(),
	replaceState: vi.fn()
}));
vi.spyOn(modelsStore, 'fetch').mockResolvedValue(undefined);
const file = () => ({
	id: 'notes',
	name: 'notes.txt',
	size: 11,
	type: 'text/plain',
	file: new File(['saved bytes'], 'notes.txt', { type: 'text/plain' }),
	textContent: 'saved bytes'
});
beforeEach(() => {
	serverStore.role = ServerRole.MODEL;
	modelsStore.models = [];
});
describe('conversation drafts', () => {
	it('preserves exact whitespace and actual attachment bytes across a fresh database load', async () => {
		const key = crypto.randomUUID(),
			draft = new ChatDraft(key);
		await draft.loaded;
		await draft.update({ message: '  unsent\ntext  ', files: [file()] });
		const reloaded = new ChatDraft(key);
		await reloaded.loaded;
		expect(reloaded.message).toBe('  unsent\ntext  ');
		expect(reloaded.files[0].file).toBeInstanceOf(File);
		expect(await reloaded.files[0].file.text()).toBe('saved bytes');
	});
	it('restores remounted composer and isolates a different conversation', async () => {
		const key = crypto.randomUUID();
		let screen = render(ChatForm, { draftKey: key });
		await expect.element(page.getByRole('textbox')).toBeEnabled();
		await page.getByRole('textbox').fill('keep in A');
		await getChatDraft(key).flush();
		await screen.unmount();
		screen = render(ChatForm, { draftKey: crypto.randomUUID() });
		await expect.element(page.getByRole('textbox')).toHaveValue('');
		await screen.unmount();
		render(ChatForm, { draftKey: key });
		await expect.element(page.getByRole('textbox')).toHaveValue('keep in A');
	});
	it("does not recover another mounted form's still-pending submission on unmount", async () => {
		const key = crypto.randomUUID(),
			draft = getChatDraft(key);
		await draft.loaded;
		const id = draft.begin({ message: 'already preparing', files: [file()] });
		const screen = render(ChatForm, { draftKey: key });
		await expect.element(page.getByPlaceholder('Ask anything...')).toHaveValue('');
		await screen.unmount();
		expect(draft.pending?.id).toBe(id);
		expect(draft.message).toBe('');
		draft.accept(id);
		await draft.flush();
		const restored = new ChatDraft(key);
		await restored.loaded;
		expect(restored.message).toBe('');
	});
	it('keeps a newer draft when the submitted snapshot is acknowledged', async () => {
		const key = crypto.randomUUID(),
			draft = getChatDraft(key);
		await draft.loaded;
		await draft.update({ message: 'first', files: [file()] });
		const id = draft.begin(draft);
		await draft.update({ message: 'second', files: [] });
		draft.accept(id);
		await draft.flush();
		const reloaded = new ChatDraft(key);
		await reloaded.loaded;
		expect(reloaded.message).toBe('second');
		expect(reloaded.files).toHaveLength(0);
	});
	it('moves the next draft to its newly assigned conversation, leaving home empty', async () => {
		const source = getChatDraft('new-chat');
		await source.loaded;
		await source.update({ message: 'next message', files: [file()] });
		const target = crypto.randomUUID();
		await moveNewChatDraft(target);
		const home = new ChatDraft('new-chat'),
			chat = new ChatDraft(target);
		await Promise.all([home.loaded, chat.loaded]);
		expect(home.message).toBe('');
		expect(home.files).toHaveLength(0);
		expect(chat.message).toBe('next message');
		expect(await chat.files[0].file.text()).toBe('saved bytes');
	});
	it('keeps edits made during a delayed transfer and forwards only already-started uploads', async () => {
		const source = getChatDraft('new-chat');
		await source.loaded;
		await source.update({ message: 'old remainder', files: [] });
		const oldUpload = source.captureFileAppender();
		const key = crypto.randomUUID(),
			destination = getChatDraft(key);
		await destination.loaded;
		const put = chatDraftDB.drafts.put.bind(chatDraftDB.drafts);
		let release!: () => void;
		const gate = new Promise<void>((resolve) => {
			release = resolve;
		});
		let started!: () => void;
		const entered = new Promise<void>((resolve) => {
			started = resolve;
		});
		let blocked = false;
		const spy = vi.spyOn(chatDraftDB.drafts, 'put').mockImplementation((row) =>
			Dexie.Promise.resolve().then(async () => {
				if (row.key === key && !blocked) {
					blocked = true;
					started();
					await gate;
				}
				return put(row);
			})
		);
		const transfer = moveNewChatDraft(key);
		await entered;
		await source.update({ message: 'new remainder typed during save', files: [] });
		release();
		await transfer;
		spy.mockRestore();
		oldUpload([file()]);
		await destination.flush();
		expect(destination.message).toBe('new remainder typed during save');
		expect(destination.files).toHaveLength(1);
		expect(source.message).toBe('');
		source.captureFileAppender()([{ ...file(), id: 'fresh' }]);
		await source.flush();
		expect(source.files[0].id).toBe('fresh');
		expect(destination.files).toHaveLength(1);
	});
	it('preserves destination typing when a source upload finishes during the same delayed save', async () => {
		const source = getChatDraft('new-chat');
		await source.loaded;
		await source.update({ message: 'transferred remainder', files: [] });
		const key = crypto.randomUUID(),
			destination = getChatDraft(key);
		await destination.loaded;
		const put = chatDraftDB.drafts.put.bind(chatDraftDB.drafts);
		let release!: () => void;
		const gate = new Promise<void>((resolve) => {
			release = resolve;
		});
		let start!: () => void;
		const entered = new Promise<void>((resolve) => {
			start = resolve;
		});
		let blocked = false;
		const spy = vi.spyOn(chatDraftDB.drafts, 'put').mockImplementation((row) =>
			Dexie.Promise.resolve().then(async () => {
				if (row.key === key && !blocked) {
					blocked = true;
					start();
					await gate;
				}
				return put(row);
			})
		);
		const move = moveNewChatDraft(key);
		await entered;
		source.appendFiles([file()]);
		const edit = destination.update({ message: 'newer destination input', files: [] });
		release();
		await Promise.all([move, edit]);
		await destination.flush();
		spy.mockRestore();
		expect(destination.message).toBe('newer destination input');
		expect(await destination.files[0].file.text()).toBe('saved bytes');
		expect(source.message).toBe('');
		const restored = new ChatDraft(key);
		await restored.loaded;
		expect(restored.message).toBe('newer destination input');
		expect(restored.files).toHaveLength(1);
	});
	it('does not erase a source draft when destination persistence fails', async () => {
		const source = getChatDraft('new-chat');
		await source.loaded;
		await source.update({ message: 'retain me', files: [] });
		const key = crypto.randomUUID(),
			destination = getChatDraft(key);
		await destination.loaded;
		const put = chatDraftDB.drafts.put.bind(chatDraftDB.drafts);
		const spy = vi
			.spyOn(chatDraftDB.drafts, 'put')
			.mockImplementation((row) =>
				row.key === key ? Dexie.Promise.reject(new Error('quota')) : put(row)
			);
		await moveNewChatDraft(key);
		spy.mockRestore();
		expect(source.message).toBe('retain me');
		expect(destination.error).toContain('could not be saved');
	});
	it('recovers interrupted preparation after reload without dropping a newer draft', async () => {
		const draft = new ChatDraft(crypto.randomUUID());
		await draft.loaded;
		const id = draft.begin({ message: 'old', files: [file()] });
		await draft.update({ message: 'new', files: [] });
		const reloaded = new ChatDraft(draft.key);
		await reloaded.loaded;
		expect(reloaded.message).toBe('old\n\nnew');
		expect(await reloaded.files[0].file.text()).toBe('saved bytes');
		draft.accept(id);
	});
	it('shows a storage failure while keeping the current text and file usable', async () => {
		const key = crypto.randomUUID();
		const screen = render(ChatForm, { draftKey: key });
		await expect.element(page.getByRole('textbox')).toBeEnabled();
		const failure = vi.spyOn(chatDraftDB.drafts, 'put').mockRejectedValue(new Error('quota'));
		await page.getByRole('textbox').fill('do not erase');
		await expect.element(page.getByRole('alert')).toHaveTextContent('could not be saved');
		await expect.element(page.getByRole('textbox')).toHaveValue('do not erase');
		failure.mockRestore();
		await page.getByRole('button', { name: 'Retry saving draft' }).click();
		await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
		const restored = new ChatDraft(key);
		await restored.loaded;
		expect(restored.message).toBe('do not erase');
		await screen.unmount();
	});
	it('acknowledges a persisted message before the generation promise finishes', async () => {
		const key = crypto.randomUUID(),
			draft = getChatDraft(key);
		await draft.loaded;
		await draft.update({ message: 'send this', files: [] });
		let finish!: (value: boolean) => void;
		const onSend = vi.fn((_text: string, _files?: ChatUploadedFile[], accepted?: () => void) => {
			accepted?.();
			return new Promise<boolean>((resolve) => {
				finish = resolve;
			});
		});
		render(ChatForm, { draftKey: key, onSend });
		await expect.element(page.getByRole('textbox')).toHaveValue('send this');
		await page.getByRole('button', { name: 'Send', exact: true }).click();
		await draft.flush();
		const reloaded = new ChatDraft(key);
		await reloaded.loaded;
		expect(reloaded.message).toBe('');
		expect(reloaded.pending).toBeNull();
		finish(true);
	});
});
