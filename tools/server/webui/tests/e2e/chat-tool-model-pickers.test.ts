import { expect, test } from '@playwright/test';

/**
 * THE CHAT SIDEBAR MUST OFFER THE HOST'S DIFFUSION MODELS ON A COLD LOAD.
 *
 * Nothing on this sidebar fetched the diffusion inventory, so a session that
 * went straight to chat saw only "Off" in both dropdowns and could not turn the
 * image or video tool on. Visiting the Images page first hid it, which is why
 * it survived: the store was already populated by then.
 */
test.setTimeout(300_000);

test('the chat sidebar lists image and video models without visiting another page', async ({
	page
}) => {
	const models = await (await page.request.get('/v1/diffusion/models')).json();
	const rows = models.data ?? [];
	const images = rows.filter((m: { category?: string }) => m.category === 'image');
	const videos = rows.filter((m: { category?: string }) => m.category === 'video');
	test.skip(images.length === 0 && videos.length === 0, 'this host has no diffusion models');

	// Straight to chat, no detour through /#/images.
	await page.goto('/#/');

	// The config sidebar starts collapsed and its section is not mounted until
	// it is opened, which is also when the inventory fetch has to happen.
	const expand = page.getByRole('button', { name: /Expand config sidebar/i });
	if (await expand.isVisible().catch(() => false)) {
		await expand.click();
	}

	const imageSelect = page.getByTestId('chat-image-model');
	const videoSelect = page.getByTestId('chat-video-model');
	await expect(imageSelect).toHaveCount(1, { timeout: 60000 });

	// A shadcn Select renders its items in a portal, and only while open, so the
	// options are counted after clicking rather than off the trigger.
	await imageSelect.click();
	const imageOptions = page.getByRole('option');
	await expect
		.poll(async () => await imageOptions.count(), { timeout: 30000 })
		.toBeGreaterThan(1); // more than the "Off" item
	const names = await imageOptions.allInnerTexts();
	await page.keyboard.press('Escape');

	if (videos.length > 0) {
		await videoSelect.click();
		await expect
			.poll(async () => await page.getByRole('option').count(), { timeout: 30000 })
			.toBeGreaterThan(1);
		await page.keyboard.press('Escape');
	}

	expect(names.join('|'), 'the host image models must be offered').toContain(images[0].id);
});
