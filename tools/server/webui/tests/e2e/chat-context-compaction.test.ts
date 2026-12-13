import { expect, test } from '@playwright/test';

/**
 * COMPACTION HAS TO FIRE ON A REAL CONVERSATION, NOT JUST IN THE PLANNER.
 *
 * Past the window the server stops the turn with finish_reason: length, so a
 * long chat used to die. The planner is unit tested; what this pins is that the
 * wiring actually reaches it: enough real turns to exceed the budget, and the
 * app says what it summarized.
 *
 * Budget is nCtx * 0.9 - 2048 tokens, and the tail (6 messages) is pinned, so
 * the conversation needs BOTH more than six messages and more than the budget:
 * hence several turns each carrying a large block, rather than one huge one.
 */
test.use({ actionTimeout: 60000 });
test.setTimeout(1_800_000);

// ~31k chars, about 7.8k tokens by the planner's chars/4 estimate. Six of
// these clear the ~27.4k token budget of a 32768 window with room to spare,
// which the first version of this test did not: 6 x 16k chars is 24k tokens,
// UNDER the budget, so nothing was compacted and the test failed for the
// arithmetic rather than for the wiring.
const BLOCK = 'The quick brown fox jumps over the lazy dog. '.repeat(700);

test('a conversation past the window is compacted, and says so', async ({ page }) => {
	const settings = await (await page.request.get('/v1/settings')).json();
	const model = settings.default_model;
	test.skip(!model, 'this host has no default model');

	// The summarizer is a chat request of its own; seeing it (or not) is what
	// separates "compaction never ran" from "compaction ran and the notice did
	// not render".
	const chatRequests: string[] = [];
	page.on('request', (req) => {
		if (req.method() === 'POST' && req.url().includes('/v1/chat/completions')) {
			chatRequests.push(req.postData() || '');
		}
	});

	await page.goto('/#/');
	const composer = page.getByPlaceholder('Ask anything...');
	await expect(composer).toBeEnabled();
	await expect
		.poll(async () => (await page.locator('body').innerText()).includes(model), { timeout: 120000 })
		.toBe(true);

	const stop = page
		.getByTestId('workspace-content')
		.getByRole('button', { name: 'Stop', exact: true });
	const notice = page.getByTestId('compaction-notice').first();

	for (let turn = 1; turn <= 8; turn++) {
		await composer.fill(
			`Reply with the single word OK and nothing else. Reference note ${turn}:\n${BLOCK}`
		);
		await composer.press('Enter');
		// The turn is done when the composer's Stop button leaves.
		await expect(stop).toBeHidden({ timeout: 600000 });
		if (await notice.isVisible()) break;
	}

	const summarizerCalls = chatRequests.filter((b) => b.includes('Summarize the conversation below'));
	console.log('turns sent:', chatRequests.length, 'summarizer calls:', summarizerCalls.length);
	expect(summarizerCalls.length, 'compaction must have asked for a summary').toBeGreaterThan(0);

	await expect(notice, 'the app must say what it summarized away').toBeVisible({ timeout: 30000 });

	// THE SUBSTANTIVE CLAIM, not the label: the oldest turns must be GONE from
	// what was sent, replaced by the summary. Comparing byte counts cannot say
	// this, because a conversation grows every turn and the compacted request is
	// still the largest one yet sent.
	const turnBodies = chatRequests.filter((b) => !b.includes('Summarize the conversation below'));
	const sent = turnBodies.at(-1) ?? '';
	const notesIn = (body: string) =>
		[1, 2, 3, 4, 5, 6, 7, 8].filter((n) => body.includes(`Reference note ${n}:`));
	console.log('last turn bytes:', sent.length, 'turns:', turnBodies.length);
	console.log('notes per request:', chatRequests.map((b) => notesIn(b).join('')).join(' | '));
	expect(sent, 'the summary must be in the request').toContain('Earlier in this conversation');
	expect(sent, 'the first turn must no longer be sent verbatim').not.toContain(
		'Reference note 1:'
	);
	expect(sent, 'and the recent turns must still be there').toContain(
		`Reference note ${turnBodies.length}:`
	);
	const text = await notice.innerText();
	expect(text).toMatch(/Context compacted: \d+ earlier messages? summarized/);
	expect(text, 'and must say the transcript is intact').toContain('transcript is unchanged');
});
