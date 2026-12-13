import { expect, test } from '@playwright/test';

/**
 * "DRAW ME A PICTURE" IN THE REAL CHAT, AGAINST A REAL HOST.
 *
 *   TEST_SERVER_URL=http://127.0.0.1:8080 \
 *     npx playwright test tests/e2e/chat-image-tool.test.ts \
 *     --config=playwright-e2e.config.ts --reporter=list
 *
 * Needs a router with BOTH a chat model and an image model, and the image model
 * set as the router's `image_model` (POST /v1/settings, or the chat sidebar's
 * "Images in chat" picker). With no image model configured the tool is not
 * offered at all and this test is skipped rather than failed -- that is the
 * documented behaviour, not a bug.
 *
 * A render takes tens of seconds and the model has to decide to call the tool,
 * so the timeout is generous. What is asserted is the thing the unit tests
 * cannot reach: that a PNG actually appears inside the assistant's message in
 * the transcript.
 */
test.use({ actionTimeout: 30000 });
test.setTimeout(600000);

test('the chat model renders a picture and it appears in the transcript', async ({ page }, info) => {
	const errors: string[] = [];
	page.on('pageerror', (error) => errors.push(error.message));

	// Every /v1/chat/completions body the page sends, so the follow-up turn's
	// tool_choice can be asserted on the DEPLOYED build -- that spelling is the
	// gemma-4 failure this feature was bitten by.
	//
	// LISTENED TO, NOT INTERCEPTED. `page.route` with `route.continue()` stalls
	// a streaming turn here: the SSE response never reaches the page and the
	// test waits out its timeout on a render that was never asked for.
	const chatBodies: Record<string, unknown>[] = [];
	page.on('request', (req) => {
		if (req.method() !== 'POST' || !req.url().includes('/v1/chat/completions')) return;
		try {
			chatBodies.push(JSON.parse(req.postData() || '{}'));
		} catch {
			// a body we cannot parse is not a reason to break the page
		}
	});

	const settings = await (await page.request.get('/v1/settings')).json();
	test.skip(!settings.image_model, 'this host has no image_model configured');
	console.log('image_model:', settings.image_model, 'default_model:', settings.default_model);

	await page.setViewportSize({ width: 1280, height: 1100 });
	await page.goto('/#/');

	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();
	// The app has to know its model before a turn will send. The picker
	// mid-truncates the visible label, so poll the DOM title attribute,
	// which carries the full model name, rather than body text.
	await expect
		.poll(async () => (await page.getByTitle(settings.default_model).count()) > 0, {
			timeout: 120000
		})
		.toBe(true);
	await composer.fill('Draw me a picture of a red fox sitting in deep snow at sunrise.');
	await composer.press('Enter');

	// The image lands as an attachment on the ASSISTANT's message.
	const attached = page.getByTestId('assistant-attachments').locator('img').first();
	await expect(attached).toBeVisible({ timeout: 540000 });

	// It is a real raster, not a broken-image icon.
	const size = await attached.evaluate((el) => ({
		w: (el as HTMLImageElement).naturalWidth,
		h: (el as HTMLImageElement).naturalHeight,
		src: (el as HTMLImageElement).src.slice(0, 32)
	}));
	console.log('attached image:', size);
	expect(size.w, 'the attachment is a decoded image').toBeGreaterThan(64);
	expect(size.h).toBeGreaterThan(64);
	expect(size.src).toContain('data:image/png');

	// The model's acknowledgement is streamed into the same message.
	await expect
		.poll(async () => (await page.getByTestId('assistant-attachments').locator('..').innerText()).length, {
			timeout: 120000
		})
		.toBeGreaterThan(0);

	await page.screenshot({
		path: info.outputPath('chat-image-tool.png'),
		fullPage: true,
		animations: 'disabled'
	});

	// THE FOLLOW-UP TURN'S SPELLING, on the deployed build. Two chat requests:
	// the one that asked, and the one that was shown the result. The second must
	// carry the tool definitions AND tool_choice 'none' -- without both,
	// gemma-4-26B answers with a hallucinated {"action":"dalle.text2im"} block.
	console.log('chat requests:', chatBodies.length);
	expect(chatBodies.length, 'the tool call must produce a follow-up turn').toBeGreaterThanOrEqual(2);
	const first = chatBodies[0] as { tools?: unknown[]; tool_choice?: string };
	const followUp = chatBodies[chatBodies.length - 1] as {
		tools?: unknown[];
		tool_choice?: string;
		messages: { role: string }[];
	};
	// LENGTH IS THE HOST'S BUSINESS, not this test's: a host with a video model
	// configured offers two tools, and pinning the count made this fail for the
	// configuration rather than for the behaviour.
	const names = (t: { tools?: unknown[] }) =>
		(t.tools ?? []).map((x) => (x as { function?: { name?: string } }).function?.name);
	expect(names(first), 'the first turn offers the image tool').toContain('generate_image');
	expect(first.tool_choice, 'the first turn must be free to call it').toBeUndefined();
	expect(
		names(followUp),
		'gemma-4 needs the definitions in the turn that shows it the result'
	).toContain('generate_image');
	expect(followUp.tool_choice, "without tool_choice 'none' gemma-4 hallucinates dalle.text2im").toBe('none');
	expect(followUp.messages.map((m) => m.role)).toContain('tool');

	expect(errors, 'no page errors').toEqual([]);
});
