import { expect, test } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';

/**
 * THE LOOP, AS A USER MEETS IT.
 *
 *   TEST_SERVER_URL=http://127.0.0.1:8080 \
 *     npx playwright test tests/e2e/chat-agent-loop.test.ts \
 *     --config=playwright-e2e.config.ts --reporter=list
 *
 * Two jobs. It pins the contract that cannot be seen from a screenshot: every
 * request shown a tool result keeps `tool_choice: 'none'` (without it
 * gemma-4-26B hallucinates a dalle block), and the run stays under its ceiling.
 * And it writes the artifacts a human reviewer judges the FEEL from: the
 * checklist, the pictures, and what the assistant actually said.
 */
const OUT = process.env.AGENT_REVIEW_DIR ?? 'test-results/agent-review';

test.setTimeout(2_400_000);

test('the agent sets a goal, renders, judges its own work, and says where it got to', async ({
	page
}) => {
	mkdirSync(OUT, { recursive: true });

	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));

	const chatBodies: Record<string, unknown>[] = [];
	page.on('request', (req) => {
		if (req.method() !== 'POST' || !req.url().includes('/v1/chat/completions')) return;
		try {
			chatBodies.push(JSON.parse(req.postData() || '{}'));
		} catch {
			// an unparseable body is not a reason to break the page
		}
	});

	const settings = await (await page.request.get('/v1/settings')).json();
	test.skip(!settings.image_model, 'this host has no image_model configured');
	console.log('model:', settings.default_model, '| image:', settings.image_model);

	await page.setViewportSize({ width: 1280, height: 1100 });
	await page.goto('/#/');

	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();
	// THE NAME IS DELIBERATELY ELIDED NOW. midTruncateModel keeps the family and
	// the quant and drops the middle, so the full string is in a title attribute
	// and never in the page text. Wait on the leading segment instead.
	const modelPrefix = settings.default_model.split('-').slice(0, 2).join('-');
	await expect
		.poll(async () => (await page.locator('body').innerText()).includes(modelPrefix), {
			timeout: 120000
		})
		.toBe(true);

	// A brief with room to be wrong: the model has to decide what "done" means.
	await composer.fill(
		'Design me a poster image: a lone red fox on a snowy ridge at sunrise, seen from the side, ' +
			'cinematic and cold. Check your own work against what makes it a good poster, and fix it ' +
			'if it falls short.'
	);
	await composer.press('Enter');

	const picture = page.getByTestId('assistant-attachments').locator('img').first();
	await expect(picture).toBeVisible({ timeout: 900000 });

	const stop = page
		.getByTestId('workspace-content')
		.getByRole('button', { name: 'Stop', exact: true });
	await expect(stop).toBeHidden({ timeout: 1_200_000 });

	// ── the artifacts a reviewer looks at ────────────────────────────────────
	await page.screenshot({ path: `${OUT}/transcript.png`, fullPage: true });

	const checklist = page.getByTestId('agent-checklist').first();
	const hasChecklist = await checklist.isVisible().catch(() => false);
	if (hasChecklist) {
		await checklist.screenshot({ path: `${OUT}/checklist.png` });
	}

	const transcript = await page.getByTestId('workspace-content').innerText();
	const pictures = await page.getByTestId('assistant-attachments').locator('img').count();
	const criteria = await page.getByTestId('agent-criterion').count();
	const footer = hasChecklist
		? await page.getByTestId('agent-footer').first().innerText().catch(() => '')
		: '';

	writeFileSync(
		`${OUT}/evidence.json`,
		JSON.stringify(
			{
				model: settings.default_model,
				checklistShown: hasChecklist,
				criteria,
				pictures,
				footer,
				chatRequests: chatBodies.length,
				// The contract, recorded so a failure says which request broke it.
				reflectTurns: chatBodies.filter((b) =>
					((b.messages ?? []) as { role?: string }[]).some((m) => m.role === 'tool')
				).length,
				transcript,
				pageErrors: errors
			},
			null,
			2
		)
	);
	console.log(
		`checklist:${hasChecklist} criteria:${criteria} pictures:${pictures} requests:${chatBodies.length}`
	);

	// ── the contract ─────────────────────────────────────────────────────────
	for (const body of chatBodies) {
		const messages = (body.messages ?? []) as { role?: string }[];
		if (messages.some((m) => m.role === 'tool')) {
			expect(
				body.tool_choice,
				"a turn shown a tool result must keep tool_choice 'none'"
			).toBe('none');
		}
	}
	expect(pictures, 'the turn produced at least one picture').toBeGreaterThan(0);
	// agenticMaxTurns defaults to 6; each cycle is at most an act and a reflect,
	// plus the opening turn and the title.
	expect(chatBodies.length, 'the run stayed under its ceiling').toBeLessThanOrEqual(6 * 2 + 3);
	expect(errors, 'no page errors').toEqual([]);
});
