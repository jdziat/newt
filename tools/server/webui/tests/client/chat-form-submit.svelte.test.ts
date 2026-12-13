import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import ChatForm from './components/ChatFormTestWrapper.svelte';
import { modelsStore } from '$lib/stores/models.svelte';
import { serverStore } from '$lib/stores/server.svelte';
import { ServerRole } from '$lib/enums';
import '../../src/app.css';

vi.mock('$app/navigation', () => ({
	afterNavigate: vi.fn(),
	beforeNavigate: vi.fn(),
	goto: vi.fn(),
	invalidateAll: vi.fn(),
	replaceState: vi.fn()
}));

vi.spyOn(modelsStore, 'fetch').mockResolvedValue(undefined);
beforeEach(() => {
	serverStore.role = ServerRole.MODEL;
	modelsStore.models = [];
	modelsStore.selectedModelId = null;
});

function deferred() {
	let resolve!: (value: boolean) => void;
	let reject!: (reason: Error) => void;
	const promise = new Promise<boolean>((yes, no) => {
		resolve = yes;
		reject = no;
	});
	return { promise, resolve, reject };
}

function enter(textarea: HTMLTextAreaElement, shiftKey = false) {
	textarea.dispatchEvent(
		new KeyboardEvent('keydown', { key: 'Enter', shiftKey, bubbles: true, cancelable: true })
	);
}

describe('ChatForm submission recovery', () => {
	it('locks Enter and form submits while attachment preparation is pending', async () => {
		const pending = deferred();
		const send = vi.fn(() => pending.promise);
		const screen = render(ChatForm, { initialMessage: 'first message', onSend: send });
		const textarea = screen.container.querySelector('textarea')!;
		enter(textarea);
		await expect.element(page.getByRole('status')).toHaveTextContent('Preparing message');
		await page.getByRole('textbox').fill('next draft');
		enter(textarea);
		screen.container
			.querySelector('form')!
			.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
		expect(send).toHaveBeenCalledTimes(1);
		await expect.element(page.getByRole('button', { name: 'Send', exact: true })).toBeDisabled();
		pending.resolve(true);
		await expect.element(page.getByRole('textbox')).toHaveValue('next draft');
		await expect.element(page.getByRole('button', { name: 'Send', exact: true })).toBeEnabled();
	});

	it.each(['false', 'throw'] as const)(
		'restores exact draft and attachment when onSend returns %s',
		async (failure) => {
			const pending = deferred();
			const file = {
				id: 'notes',
				name: 'notes.txt',
				size: 5,
				type: 'text/plain',
				file: new File(['notes'], 'notes.txt', { type: 'text/plain' })
			};
			const send = vi
				.fn()
				.mockImplementationOnce(() => pending.promise)
				.mockResolvedValue(true);
			render(ChatForm, { initialMessage: '  keep spacing  ', uploadedFiles: [file], onSend: send });
			await page.getByRole('button', { name: 'Send', exact: true }).click();
			if (failure === 'false') pending.resolve(false);
			else pending.reject(new Error('attachment preparation failed'));
			await expect
				.element(page.getByRole('alert'))
				.toHaveTextContent('Your draft is ready to try again');
			await expect.element(page.getByRole('textbox')).toHaveValue('  keep spacing  ');
			await page.getByRole('button', { name: 'Send', exact: true }).click();
			expect(send).toHaveBeenCalledTimes(2);
			expect(send.mock.calls[1]).toEqual(['keep spacing', [file]]);
		}
	);

	it('keeps a newer draft and recovers the failed message only on explicit request', async () => {
		await page.viewport(390, 844);
		const pending = deferred();
		render(ChatForm, { initialMessage: 'unsent message', onSend: () => pending.promise });
		await page.getByRole('button', { name: 'Send', exact: true }).click();
		await page.getByRole('textbox').fill('new message');
		pending.reject(new Error('failed later'));
		await expect.element(page.getByRole('alert')).toHaveTextContent('Your new draft is unchanged');
		await expect.element(page.getByRole('textbox')).toHaveValue('new message');
		await page.screenshot({ path: '/tmp/chat-form-new-draft-recovery.png' });
		await page.getByRole('button', { name: 'Add unsent message to draft' }).click();
		await expect.element(page.getByRole('textbox')).toHaveValue('unsent message\n\nnew message');
	});

	it('preserves attachments added while a failed submission was pending', async () => {
		const pending = deferred();
		const makeFile = (id: string) => ({
			id,
			name: `${id}.txt`,
			size: 4,
			type: 'text/plain',
			file: new File(['text'], `${id}.txt`, { type: 'text/plain' })
		});
		const oldFile = makeFile('old'),
			newFile = makeFile('new');
		const send = vi
			.fn()
			.mockImplementationOnce(() => pending.promise)
			.mockResolvedValue(true);
		const screen = render(ChatForm, {
			initialMessage: 'old text',
			uploadedFiles: [oldFile],
			onSend: send
		});
		await page.getByRole('button', { name: 'Send', exact: true }).click();
		await screen.rerender({ uploadedFiles: [newFile] });
		pending.resolve(false);
		await page.getByRole('button', { name: 'Add unsent message to draft' }).click();
		await page.getByRole('button', { name: 'Send', exact: true }).click();
		expect(send.mock.calls[1]).toEqual(['old text', [oldFile, newFile]]);
	});

	it('keeps streaming Stop available and Shift+Enter does not send', async () => {
		const pending = deferred();
		const send = vi.fn(() => pending.promise),
			stop = vi.fn();
		const screen = render(ChatForm, { initialMessage: 'message', onSend: send, onStop: stop });
		enter(screen.container.querySelector('textarea')!, true);
		screen.container.querySelector('textarea')!.dispatchEvent(
			new KeyboardEvent('keydown', {
				key: 'Enter',
				isComposing: true,
				bubbles: true,
				cancelable: true
			})
		);
		expect(send).not.toHaveBeenCalled();
		await page.getByRole('button', { name: 'Send', exact: true }).click();
		await screen.rerender({ isLoading: true });
		await page.getByRole('button', { name: 'Stop', exact: true }).click();
		expect(stop).toHaveBeenCalledOnce();
		pending.resolve(true);
	});
});
