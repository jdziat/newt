import { expect, test } from '@playwright/test';

test.use({ actionTimeout: 10000 });

test('unsubmitted chat text and attachment survive navigation/reload and send exactly once', async ({
	page
}, info) => {
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));
	await page.setViewportSize({ width: 1280, height: 900 });
	await page.addInitScript(() => {
		const put = IDBObjectStore.prototype.put;
		IDBObjectStore.prototype.put = function (value, key) {
			if (
				(window as Window & { failChatDraftWrites?: boolean }).failChatDraftWrites &&
				this.transaction.db.name === 'LlamaChatDrafts'
			)
				throw new DOMException('Test quota failure', 'QuotaExceededError');
			return key === undefined ? put.call(this, value) : put.call(this, value, key);
		};
	});
	await page.goto('/#/');
	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();
	const text = '  Read the attached note and answer with its color.  ';
	await page.evaluate(() => {
		(window as Window & { failChatDraftWrites?: boolean }).failChatDraftWrites = true;
	});
	await composer.fill(text);
	await expect(page.getByRole('alert')).toContainText('could not be saved');
	await page.waitForTimeout(500);
	await page.screenshot({
		path: info.outputPath('chat-draft-storage-failure.png'),
		fullPage: true,
		animations: 'disabled'
	});
	await page.evaluate(() => {
		(window as Window & { failChatDraftWrites?: boolean }).failChatDraftWrites = false;
	});
	await page.getByRole('button', { name: 'Retry saving draft' }).click();
	await expect(page.getByRole('alert')).not.toBeVisible();
	await page
		.locator('input[type=file]')
		.first()
		.setInputFiles({
			name: 'saved-note.txt',
			mimeType: 'text/plain',
			buffer: Buffer.from('The color is azure.\n')
		});
	await expect(page.getByText('saved-note.txt', { exact: true })).toBeVisible();
	await expect
		.poll(() =>
			page.evaluate(async () => {
				const db = await new Promise<IDBDatabase>((resolve, reject) => {
					const r = indexedDB.open('LlamaChatDrafts');
					r.onsuccess = () => resolve(r.result);
					r.onerror = () => reject(r.error);
				});
				const record = await new Promise<{ message: string; files: { file: File }[] }>(
					(resolve, reject) => {
						const r = db.transaction('drafts').objectStore('drafts').get('new-chat');
						r.onsuccess = () => resolve(r.result);
						r.onerror = () => reject(r.error);
					}
				);
				db.close();
				return record?.files?.length;
			})
		)
		.toBe(1);
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Model Browser', exact: true })
		.click();
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Chat', exact: true })
		.click();
	await expect(composer).toHaveValue(text);
	await expect(page.getByText('saved-note.txt', { exact: true })).toBeVisible();
	await page.reload();
	await expect(composer).toHaveValue(text);
	await expect(page.getByText('saved-note.txt', { exact: true })).toBeVisible();
	await page.waitForTimeout(500);
	await page.screenshot({
		path: info.outputPath('chat-draft-restored.png'),
		fullPage: true,
		animations: 'disabled'
	});
	const posts: unknown[] = [];
	page.on('request', (request) => {
		if (request.method() === 'POST' && request.url().includes('/chat/completions'))
			posts.push(request.postDataJSON());
	});
	const response = page.waitForResponse(
		(response) =>
			response.url().includes('/chat/completions') && response.request().method() === 'POST'
	);
	await page.getByRole('button', { name: 'Send', exact: true }).click();
	const generated = await response;
	expect(generated.ok()).toBeTruthy();
	await generated.finished();
	await expect(page.getByRole('button', { name: 'Stop', exact: true })).not.toBeVisible();
	await expect(composer).toHaveValue('');
	expect(posts).toHaveLength(1);
	expect(JSON.stringify(posts[0])).toContain('The color is azure.');
	await page.waitForTimeout(500);
	await page.screenshot({
		path: info.outputPath('chat-draft-sent.png'),
		fullPage: true,
		animations: 'disabled'
	});
	await page.reload();
	await expect(composer).toHaveValue('');
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Chat', exact: true })
		.click();
	await expect(composer).toHaveValue('');
	expect(posts).toHaveLength(1);
	// A delayed conversion belongs to its originating conversation, even after
	// the user opens a different composer before FileReader finishes.
	await page.waitForTimeout(500);
	if (
		await page
			.getByRole('button', { name: text.trim(), exact: true })
			.evaluate((el) => el.getBoundingClientRect().left < 0)
	)
		await page.getByRole('button', { name: 'Toggle Sidebar', exact: true }).click();
	await page.getByRole('button', { name: text.trim(), exact: true }).click();
	await expect(
		page.getByRole('main', { name: 'Welcome screen with file drop zone' })
	).not.toBeVisible();
	await expect(composer).toHaveValue('');
	await composer.fill('Draft for the existing conversation');
	await page.evaluate(() => {
		const original = FileReader.prototype.readAsText;
		FileReader.prototype.readAsText = function (blob, encoding) {
			setTimeout(() => original.call(this, blob, encoding), 700);
		};
	});
	await page
		.locator('input[type=file]')
		.first()
		.setInputFiles({
			name: 'delayed.txt',
			mimeType: 'text/plain',
			buffer: Buffer.from('Late attachment stays with its owner.')
		});
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Chat', exact: true })
		.click();
	await expect(
		page.getByRole('main', { name: 'Welcome screen with file drop zone' })
	).toBeVisible();
	await expect(composer).toHaveValue('');
	await composer.fill('Separate new-chat draft');
	await page.waitForTimeout(1000);
	await expect(page.getByText('delayed.txt', { exact: true })).not.toBeVisible();
	await page.waitForTimeout(500);
	if (
		await page
			.getByRole('button', { name: text.trim(), exact: true })
			.evaluate((el) => el.getBoundingClientRect().left < 0)
	)
		await page.getByRole('button', { name: 'Toggle Sidebar', exact: true }).click();
	await page.getByRole('button', { name: text.trim(), exact: true }).click();
	await expect(composer).toHaveValue('Draft for the existing conversation');
	await expect(page.getByText('delayed.txt', { exact: true })).toBeVisible();
	await page.reload();
	await expect(composer).toHaveValue('Draft for the existing conversation');
	await expect(page.getByText('delayed.txt', { exact: true })).toBeVisible();
	await page.waitForTimeout(500);
	await page.screenshot({
		path: info.outputPath('chat-draft-ownership.png'),
		fullPage: true,
		animations: 'disabled'
	});
	await page
		.locator('nav[aria-label="Primary"]')
		.getByRole('link', { name: 'Chat', exact: true })
		.click();
	await expect(composer).toHaveValue('Separate new-chat draft');
	expect(errors).toEqual([]);
	await info.attach('request.json', {
		body: JSON.stringify(posts[0], null, 2),
		contentType: 'application/json'
	});
});
