import { test, expect } from '@playwright/test';

test('Krea2 ancestral controls send eta and retain effective seed in results', async ({
	page
}, testInfo) => {
	const png =
		'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII=';
	await page.route('**/v1/diffusion/models', (r) =>
		r.fulfill({
			json: {
				data: [
					{
						id: 'krea.gguf',
						path: '/models/krea.gguf',
						architecture: 'krea2',
						category: 'image',
						status: 'loaded'
					}
				]
			}
		})
	);
	const requests: Record<string, unknown>[] = [];
	await page.route('**/v1/images/generations', async (r) => {
		const body = r.request().postDataJSON();
		requests.push(body);
		await r.fulfill({
			contentType: 'text/event-stream',
			body:
				`data: ${JSON.stringify({ step: 1, total_steps: 8, progress: 0.125 })}\n\n` +
				`data: ${JSON.stringify({ created: 1234 + requests.length, sampler: body.sampler, eta: body.eta ?? 0, seed: body.seed ?? 9876, data: [{ b64_json: png }] })}\n\n`
		});
	});
	await page.goto('/#/images');
	await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill('sampler smoke');
	await page.getByRole('button', { name: 'Show advanced settings', exact: true }).click();
	const sampler = page.getByRole('combobox', { name: 'Sampler', exact: true });
	await expect(sampler).toHaveValue('euler');
	await sampler.selectOption('euler_ancestral');
	await page.getByLabel('Ancestral noise (eta)', { exact: true }).fill('0');
	await page.getByRole('spinbutton', { name: 'Seed, -1 for random', exact: true }).fill('0');
	await page.getByRole('button', { name: 'Generate', exact: true }).click();
	await expect(page.getByText('Euler Ancestral (eta 0)', { exact: false })).toBeVisible();
	expect(requests[0]).toMatchObject({ sampler: 'euler_ancestral', eta: 0, seed: 0 });
	await page.screenshot({ path: testInfo.outputPath('ancestral-result.png'), fullPage: true });
	// Default Euler after ancestral must not inherit eta or stochastic settings.
	await sampler.selectOption('euler');
	await page.getByRole('button', { name: 'Generate', exact: true }).click();
	await expect.poll(() => requests.length).toBe(2);
	expect(requests[1].sampler).toBe('euler');
	expect(requests[1]).not.toHaveProperty('eta');
});
