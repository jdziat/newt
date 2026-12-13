import { expect, test, type Page } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';
const realBackend = process.env.COLLECTIONS_REAL_E2E === '1';

// Shell checks require a running server. Creating a collection additionally
// requires PostgreSQL and explicit opt-in; once enabled, backend failures fail.
// TEST_SERVER_URL=http://127.0.0.1:60683 COLLECTIONS_REAL_E2E=1 \
//   npx playwright test tests/e2e/collections.test.ts --config=playwright-e2e.config.ts
async function openCollections(page: Page) {
	await page.goto(`${SERVER_URL}/#/collections`, { timeout: 15000 });
	await expect(page.getByTestId('collections-workbench')).toBeVisible();
	const create = page.getByTestId('new-collection-btn');
	await expect(create).toBeAttached();
	const bounds = await create.boundingBox();
	if (!bounds || bounds.x < 0)
		await page.getByRole('button', { name: 'Toggle Sidebar', exact: true }).click();
	await expect(create).toBeInViewport({ ratio: 1 });
}

test.describe('Collections E2E', () => {
	test('static shell: sidebar renders and New Collection dialog opens', async ({ page }, info) => {
		await openCollections(page);
		await page.getByTestId('new-collection-btn').click();
		await expect(page.getByRole('dialog')).toBeVisible();
		await expect(page.getByTestId('new-collection-name-input')).toBeVisible();
		await expect(page.getByTestId('create-collection-confirm-btn')).toBeDisabled();
		await page.screenshot({
			path: info.outputPath('collections-shell.png'),
			fullPage: true,
			animations: 'disabled'
		});
	});

	test('live server: create collection appears in list after reload', async ({ page }, info) => {
		test.skip(!realBackend, 'Set COLLECTIONS_REAL_E2E=1 for the real PostgreSQL create test.');
		await openCollections(page);
		await page.getByTestId('new-collection-btn').click();
		const name = `e2e-collections-${Date.now()}`;
		await page.getByTestId('new-collection-name-input').fill(name);
		await expect(page.getByTestId('create-collection-confirm-btn')).toBeEnabled();
		const created = page.waitForResponse(
			(response) =>
				new URL(response.url()).pathname.endsWith('/v1/collections') &&
				response.request().method() === 'POST'
		);
		await page.getByTestId('create-collection-confirm-btn').click();
		const response = await created;
		expect(response.status()).toBe(200);
		expect(response.request().postDataJSON()).toEqual({ name });
		const body = await response.json();
		expect(body.collection_id).toEqual(expect.any(String));
		expect(body.collection_id.length).toBeGreaterThan(0);
		await info.attach('created-collection.json', {
			body: JSON.stringify({ request: { name }, response: body }, null, 2),
			contentType: 'application/json'
		});
		await expect(page.getByRole('dialog')).not.toBeVisible();
		await expect(page.getByTestId(`collection-item-${body.collection_id}`)).toHaveText(name);
		await openCollections(page);
		await expect(page.getByTestId(`collection-item-${body.collection_id}`)).toHaveText(name);
		await page.screenshot({
			path: info.outputPath('collections-created-reloaded.png'),
			fullPage: true,
			animations: 'disabled'
		});
	});

	test('forecast page: Model selector renders with Base model default', async ({ page }, info) => {
		await page.goto(`${SERVER_URL}/#/forecast`, { timeout: 15000 });
		const model = page.getByTestId('model-select');
		await expect(model).toBeVisible();
		await expect(model).toHaveValue('');
		await expect(model.locator('option:checked')).toHaveText('Base model');
		await page.screenshot({
			path: info.outputPath('forecast-model-selector.png'),
			fullPage: true,
			animations: 'disabled'
		});
	});
});
