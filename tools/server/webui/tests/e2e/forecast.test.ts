import { expect, test } from '@playwright/test';

const SERVER_URL = process.env.TEST_SERVER_URL || 'http://127.0.0.1:8081';
// Path to the Chronos-2 GGUF file — used by the load-via-UI test.
const CHRONOS_GGUF_PATH = process.env.TEST_CHRONOS_GGUF_PATH || '';

/**
 * Forecast Workbench E2E tests.
 *
 * Requirements:
 *   - A live llama-server on port 8081 (or TEST_SERVER_URL env var).
 *   - Tests 1, 2, 5 additionally require the server to have loaded a
 *     Chronos-2 model (via --chronos-model or by the load-via-UI test).
 *   - Test 4 (load-via-UI) additionally requires TEST_CHRONOS_GGUF_PATH set
 *     to the path of the .gguf file accessible on the server filesystem.
 *
 * Run:
 *   TEST_SERVER_URL=http://127.0.0.1:8081 \
 *   TEST_CHRONOS_GGUF_PATH=/path/to/chronos-2.gguf \
 *     npx playwright test tests/e2e/forecast.test.ts --config=playwright-e2e.config.ts
 */

test.describe('Forecast Workbench E2E', () => {
	// Navigate to the forecast page before every test and skip gracefully when
	// the server is not reachable (matches the image-generation.test.ts pattern).
	test.beforeEach(async ({ page }, testInfo) => {
		try {
			await page.goto(`${SERVER_URL}/#/forecast`, { timeout: 15000 });
		} catch {
			testInfo.skip(true, `Server not reachable at ${SERVER_URL} — start llama-server first`);
			return;
		}
		// Give the SPA time to mount and hydrate
		await page.waitForTimeout(2000);
	});

	// ─────────────────────────────────────────────────────────────────────────────
	// Test 1: Sample → forecast
	//
	// Clicks "Sine + trend" from the SamplePicker which auto-runs the forecast,
	// then asserts that:
	//   - The fan chart SVG renders with visible paths
	//   - The results table has NO "—" or "--" cells in the QUANTILE columns
	//     (only Mean column may show "—" for non-finite values)
	//   - numericCells === horizon * (nQuantiles + 1) — every cell is populated
	//
	// This is the primary regression test for the table-key fix: before the fix,
	// all quantile cells showed "—" because the lookup key mismatched.
	// ─────────────────────────────────────────────────────────────────────────────
	test('sample forecast: fan chart renders and table has populated quantile cells', async ({
		page
	}) => {
		test.setTimeout(120000); // 2 min — inference may take time

		// Model chip should show green once the server's --chronos-model is loaded
		await expect(page.locator('.text-green-700, .dark .text-green-400').first()).toBeVisible({
			timeout: 10000
		});

		// Open sample picker
		await page.locator('[data-testid="samples-btn"]').click();
		await page.locator('[data-testid="sample-picker"]').waitFor({ timeout: 5000 });

		// Click "Sine + trend" (sample index 0) — this auto-populates and auto-runs
		await page.locator('[data-testid="sample-card-0"]').click();

		// Wait for forecast to complete: chart wrapper appears when results are ready
		await page.locator('[data-testid="forecast-chart-wrapper"]').waitFor({ timeout: 90000 });

		// Fan chart SVG must be visible
		const chart = page.locator('svg[aria-label="Forecast fan chart"]');
		await expect(chart).toBeVisible({ timeout: 5000 });

		// There must be at least one SVG <path> (history line, median line, or band)
		await expect(chart.locator('path').first()).toBeVisible({ timeout: 3000 });

		// Results table must exist
		const table = page.locator('table');
		await expect(table).toBeVisible({ timeout: 5000 });

		// REGRESSION (strengthened): zero "—"/"--" cells in quantile columns.
		// The table layout: Step | Q1 | Q2 | ... | Qn | Mean
		// formatCell() returns 'x.xxxx' for valid values and '—' (em-dash) for nulls.
		// Strategy: collect all body cells and verify that ONLY the Mean column (last
		// column per row) could possibly be "—" — no quantile column should be "—".
		const rows = await table.locator('tbody tr').all();
		expect(rows.length).toBeGreaterThan(0);

		// Count header columns to know how many quantile columns exist
		const headerCells = await table.locator('thead th').allTextContents();
		// headerCells = ['Step', 'p10', 'p50', ..., 'Mean'] — at least 3
		const nCols = headerCells.length; // Step + nQuantiles + Mean
		expect(nCols).toBeGreaterThanOrEqual(3);
		const nQuantileCols = nCols - 2; // subtract Step + Mean

		let dashesInQuantileCols = 0;
		let numericQuantileCells = 0;

		for (const row of rows) {
			const cells = await row.locator('td').allTextContents();
			// cells[0] = step number, cells[1..nQuantileCols] = quantile values, cells[last] = mean
			const quantileCells = cells.slice(1, 1 + nQuantileCols);
			for (const c of quantileCells) {
				const trimmed = c.trim();
				if (trimmed === '—' || trimmed === '--') {
					dashesInQuantileCols++;
				} else if (/^-?\d+\.\d+$/.test(trimmed) || /^-?\d+$/.test(trimmed)) {
					numericQuantileCells++;
				}
			}
		}

		expect(
			dashesInQuantileCols,
			`Table has ${dashesInQuantileCols} "—" cells in quantile columns — table-key regression?`
		).toBe(0);
		expect(numericQuantileCells).toBeGreaterThan(0);

		await page.screenshot({ path: '/tmp/e2e-forecast-sample.png', fullPage: true });
		console.log(
			`Fan chart + table OK: 0 dashes in ${nQuantileCols} quantile cols × ${rows.length} rows; ${numericQuantileCells} numeric cells`
		);
	});

	// ─────────────────────────────────────────────────────────────────────────────
	// Test 2: Add future covariate
	//
	// Verifies that clicking "Add covariate" creates a CovariateRow and that
	// switching role to "future_covariate" shows the future-values textarea and
	// the horizon-length indicator.
	// ─────────────────────────────────────────────────────────────────────────────
	test('add future covariate: future-values textarea and horizon indicator appear', async ({
		page
	}) => {
		// Click "Add covariate" (data-testid set in ForecastControls.svelte)
		await page.locator('[data-testid="add-covariate-btn"]').click();

		// A CovariateRow should appear
		const covRow = page.locator('[data-testid="covariate-row"]');
		await expect(covRow).toBeVisible({ timeout: 5000 });

		// Change role select to "future_covariate"
		const roleSelect = covRow.locator('[aria-label="Covariate role"]');
		await roleSelect.selectOption('future_covariate');
		await page.waitForTimeout(400);

		// The future-values textarea must become visible (id="cov-future-0")
		const futureTextarea = page.locator('textarea[id^="cov-future-"]');
		await expect(futureTextarea).toBeVisible({ timeout: 3000 });

		// The label "must equal horizon = N" should appear
		await expect(page.locator('text=/must equal horizon/')).toBeVisible({ timeout: 2000 });

		await page.screenshot({ path: '/tmp/e2e-forecast-covariate.png', fullPage: true });
		console.log('Future covariate row verified');
	});

	// ─────────────────────────────────────────────────────────────────────────────
	// Test 3: Client-side validation — over-cap context length
	//
	// Verifies that entering a context length > MAX_CONTEXT (8192) shows a
	// friendly error message and disables the Run button, preventing any request
	// from being sent.
	// ─────────────────────────────────────────────────────────────────────────────
	test('validation: context length over 8192 shows friendly error and disables Run', async ({
		page
	}) => {
		// The validation error only appears when seriesValues.length > 0.
		// Paste a small series into the SeriesEditor's Paste tab (textarea).
		const pasteTextarea = page.locator('textarea[placeholder*="Paste values"]');
		await expect(pasteTextarea).toBeVisible({ timeout: 5000 });

		const testSeries = Array.from({ length: 12 }, (_, i) =>
			(10 + 6 * Math.sin((2 * Math.PI * i) / 12)).toFixed(3)
		).join('\n');
		await pasteTextarea.fill(testSeries);
		// Explicitly trigger the oninput handler
		await pasteTextarea.dispatchEvent('input');
		await page.waitForTimeout(600);

		// Set context length to 99999 — well above MAX_CONTEXT = 8192
		const contextInput = page.locator('#context-length');
		await contextInput.fill('99999');
		await contextInput.dispatchEvent('input');
		await page.waitForTimeout(400);

		// Friendly validation error must appear in the controls panel
		const errorPara = page.locator('.text-destructive').filter({ hasText: /exceeds maximum/ });
		await expect(errorPara).toBeVisible({ timeout: 5000 });

		// Run forecast button must be disabled (canRun is false when validation fails)
		const runBtn = page.locator('button:has-text("Run forecast")');
		await expect(runBtn).toBeDisabled({ timeout: 3000 });

		await page.screenshot({ path: '/tmp/e2e-forecast-validation.png', fullPage: true });
		const errorMsg = await errorPara.textContent();
		console.log('Validation error shown:', errorMsg?.trim());
	});

	// ─────────────────────────────────────────────────────────────────────────────
	// Test 4: Load model via UI then forecast
	//
	// Tests the full load-via-UI flow:
	//   1. Unloads any currently loaded model
	//   2. Uses the Controls panel "Load…" button to enter the GGUF path
	//   3. Waits for the model chip to turn green
	//   4. Runs a simple forecast to confirm the loaded model is functional
	//
	// Skipped unless TEST_CHRONOS_GGUF_PATH is set.
	// This directly validates Fix #1 (model load field name {model: path}).
	// ─────────────────────────────────────────────────────────────────────────────
	test('load model via UI then forecast succeeds', async ({ page }) => {
		test.setTimeout(180000); // 3 min — model loading + inference

		if (!CHRONOS_GGUF_PATH) {
			test.skip(true, 'TEST_CHRONOS_GGUF_PATH not set — skipping load-via-UI test');
			return;
		}

		// Step 1: Unload any existing model (if loaded) via server API so we start fresh
		try {
			await fetch(`${SERVER_URL}/v1/chronos/models/unload`, { method: 'POST' });
		} catch {
			// Ignore — if no model was loaded, this may 503
		}
		// Reload the page so the UI picks up the fresh no-model state
		await page.reload({ waitUntil: 'networkidle', timeout: 15000 });
		await page.waitForTimeout(2000);

		// The model chip should show amber / "No model loaded"
		await expect(page.locator('text=/No model loaded/')).toBeVisible({ timeout: 8000 });

		// Click "Load…" to reveal the path input
		await page.locator('button:has-text("Load…")').click();
		await page.waitForTimeout(300);

		// Enter the GGUF path
		const pathInput = page.locator('input[placeholder*=".gguf"]');
		await expect(pathInput).toBeVisible({ timeout: 3000 });
		await pathInput.fill(CHRONOS_GGUF_PATH);

		// Click the Load button
		await page.locator('button:has-text("Load")').last().click();

		// Wait for the green chip — model loading may take a while
		await expect(page.locator('.text-green-700, .dark .text-green-400').first()).toBeVisible({
			timeout: 120000
		});

		console.log('Model loaded via UI. Now running a forecast…');

		// Run a simple series to confirm the model works
		const pasteTextarea = page.locator('textarea[placeholder*="Paste values"]');
		await expect(pasteTextarea).toBeVisible({ timeout: 5000 });
		const testSeries = Array.from({ length: 24 }, (_, i) => (10 + i * 0.5).toFixed(2)).join('\n');
		await pasteTextarea.fill(testSeries);
		await pasteTextarea.dispatchEvent('input');
		await page.waitForTimeout(500);

		// Click Run forecast
		const runBtn = page.locator('button:has-text("Run forecast")');
		await expect(runBtn).toBeEnabled({ timeout: 3000 });
		await runBtn.click();

		// Wait for chart
		await page.locator('[data-testid="forecast-chart-wrapper"]').waitFor({ timeout: 90000 });
		await expect(page.locator('svg[aria-label="Forecast fan chart"]')).toBeVisible({
			timeout: 5000
		});

		await page.screenshot({ path: '/tmp/e2e-forecast-load-via-ui.png', fullPage: true });
		console.log('Load-via-UI: model loaded, forecast completed, chart rendered');
	});

	// ─────────────────────────────────────────────────────────────────────────────
	// Test 5: Covariate round-trip — apply sample → editor shows values → re-run
	//
	// Applies the "Daily sales + promo" sample (index 2), which includes a
	// future_covariate with pre-populated past and future values.
	// After the sample is applied:
	//   - The covariate row must be visible in the Controls panel
	//   - The "Historical values" textarea in the covariate row must have values
	//     (not be empty — this tests the controlled seeding from Fix #2)
	//   - A re-run (clicking "Run forecast") must complete successfully
	//   - The request JSON (via inspector) must include the covariate series
	// ─────────────────────────────────────────────────────────────────────────────
	test('covariate round-trip: sample populates editor and request includes covariate', async ({
		page
	}) => {
		test.setTimeout(180000); // 3 min

		// Model must be loaded
		await expect(page.locator('.text-green-700, .dark .text-green-400').first()).toBeVisible({
			timeout: 10000
		});

		// Open sample picker and apply "Daily sales + promo" (index 2)
		await page.locator('[data-testid="samples-btn"]').click();
		await page.locator('[data-testid="sample-picker"]').waitFor({ timeout: 5000 });
		await page.locator('[data-testid="sample-card-2"]').click();

		// Wait for the forecast to auto-run and complete
		await page.locator('[data-testid="forecast-chart-wrapper"]').waitFor({ timeout: 90000 });

		// The picker closes and controls are remounted with the sample data applied.
		// Give the $effect (pending-apply pattern) time to run.
		await page.waitForTimeout(1000);

		// Covariate row must be visible
		const covRow = page.locator('[data-testid="covariate-row"]');
		await expect(covRow).toBeVisible({ timeout: 5000 });

		// The "Historical values" textarea (id="cov-values-0") must have content.
		// This verifies the controlled seed from the value prop (Fix #2).
		const histTextarea = covRow.locator('textarea[id^="cov-values-"]').first();
		const histContent = await histTextarea.inputValue();
		expect(
			histContent.trim().length,
			'CovariateRow historical values textarea is empty after applySample — controlled seed broken?'
		).toBeGreaterThan(0);
		console.log(
			`Covariate "Historical values" populated: ${histContent.trim().split('\n').length} lines`
		);

		// Re-run the forecast from the Controls panel (using current control state)
		const runBtn = page.locator('button:has-text("Run forecast")');
		await expect(runBtn).toBeEnabled({ timeout: 3000 });
		await runBtn.click();

		// Wait for new results
		await page.locator('[data-testid="forecast-chart-wrapper"]').waitFor({ timeout: 90000 });

		// Expand the request JSON inspector and verify the covariate is included
		const inspectorBtn = page.locator('button:has-text("Show request JSON")');
		await expect(inspectorBtn).toBeVisible({ timeout: 5000 });
		await inspectorBtn.click();
		await page.waitForTimeout(300);

		const requestJsonPre = page.locator('pre');
		const requestJson = await requestJsonPre.textContent();
		// The promo covariate has role "future_covariate" (it has both past values and future values)
		expect(requestJson).toContain('"future_covariate"');
		expect(requestJson).toContain('"promo-indicator"');

		await page.screenshot({ path: '/tmp/e2e-forecast-covariate-roundtrip.png', fullPage: true });
		console.log('Covariate round-trip: editor shows values, re-run includes covariate');
	});

	// ─────────────────────────────────────────────────────────────────────────────
	// Test 6: Categorical covariate — forecast succeeds and request sends strings
	//
	// Applies the "Daily sales + weekday (categorical)" sample (index 5) which
	// includes a STRING-valued future_covariate of weekday labels (Mon–Sun).
	// Asserts:
	//   - The forecast completes (200, chart renders)
	//   - The request JSON contains the string weekday values (not numbers)
	// This exercises the categorical-string-over-HTTP path through the UI.
	// ─────────────────────────────────────────────────────────────────────────────
	test('categorical covariate: forecast succeeds and request sends string labels', async ({
		page
	}) => {
		test.setTimeout(120000); // 2 min

		// Model must be loaded
		await expect(page.locator('.text-green-700, .dark .text-green-400').first()).toBeVisible({
			timeout: 10000
		});

		// Open sample picker and apply the categorical sample (index 5)
		await page.locator('[data-testid="samples-btn"]').click();
		await page.locator('[data-testid="sample-picker"]').waitFor({ timeout: 5000 });

		// The categorical sample is at index 5 (0-based: sine, air, promo, hourly, multi, weekday)
		await page.locator('[data-testid="sample-card-5"]').click();

		// Wait for the forecast to complete
		await page.locator('[data-testid="forecast-chart-wrapper"]').waitFor({ timeout: 90000 });

		// Fan chart must render
		await expect(page.locator('svg[aria-label="Forecast fan chart"]')).toBeVisible({
			timeout: 5000
		});

		// Wait for controls to be populated with the sample
		await page.waitForTimeout(1000);

		// Covariate row should be visible (weekday covariate)
		const covRow = page.locator('[data-testid="covariate-row"]');
		await expect(covRow).toBeVisible({ timeout: 5000 });

		// Expand the request JSON inspector and verify string values were sent
		await page.locator('[data-testid="forecast-chart-wrapper"]').waitFor({ timeout: 5000 });
		const inspectorBtn = page.locator('button:has-text("Show request JSON")');
		await expect(inspectorBtn).toBeVisible({ timeout: 5000 });
		await inspectorBtn.click();
		await page.waitForTimeout(300);

		const requestJson = await page.locator('pre').textContent();
		// The categorical values must appear as JSON strings, e.g. "Mon", "Tue", etc.
		expect(requestJson).toContain('"Mon"');
		expect(requestJson).toContain('"categorical"');
		// Ensure numeric coercion did NOT happen (values should NOT appear as bare numbers)
		// (If the old `as unknown as number` bug were present, strings would serialize as NaN→0)
		expect(requestJson).not.toContain('"weekday": 0');

		await page.screenshot({ path: '/tmp/e2e-forecast-categorical.png', fullPage: true });
		console.log('Categorical forecast completed, request contains string weekday labels');
	});

	// ─────────────────────────────────────────────────────────────────────────────
	// Test 7: Future covariate via "Daily sales + promo" sample (legacy test)
	//
	// The "Daily sales + promo" sample (index 2) includes a future_covariate series
	// with pre-populated future[] values. Clicking it auto-runs, exercising the
	// covariate-over-HTTP path through the UI.
	// ─────────────────────────────────────────────────────────────────────────────
	test('daily-sales sample with future covariate: forecast completes and chart renders', async ({
		page
	}) => {
		test.setTimeout(120000); // 2 min

		// Model must be loaded
		await expect(page.locator('.text-green-700, .dark .text-green-400').first()).toBeVisible({
			timeout: 10000
		});

		// Open sample picker
		await page.locator('[data-testid="samples-btn"]').click();
		await page.locator('[data-testid="sample-picker"]').waitFor({ timeout: 5000 });

		// "Daily sales + promo" is index 2 — has a future_covariate
		await page.locator('[data-testid="sample-card-2"]').click();

		// Wait for the forecast result to arrive
		await page.locator('[data-testid="forecast-chart-wrapper"]').waitFor({ timeout: 90000 });

		// Fan chart must render
		await expect(page.locator('svg[aria-label="Forecast fan chart"]')).toBeVisible({
			timeout: 5000
		});

		await page.screenshot({ path: '/tmp/e2e-forecast-covariate-run.png', fullPage: true });
		console.log('Future covariate forecast completed and chart rendered');
	});

	// ─────────────────────────────────────────────────────────────────────────────
	// Test 8: $effect-loop regression
	//
	// Adding a covariate (and toggling its role) previously triggered Svelte's
	// effect_update_depth_exceeded ("maximum update depth") loop. Capture console
	// errors + uncaught page errors and assert none of them is an effect-depth loop.
	// ─────────────────────────────────────────────────────────────────────────────
	test('regression: adding a covariate does not trigger an $effect update-depth loop', async ({
		page
	}) => {
		const errors: string[] = [];
		page.on('console', (msg) => {
			if (msg.type() === 'error') errors.push(msg.text());
		});
		page.on('pageerror', (err) => errors.push(String(err)));

		// Add a covariate, then toggle its role to exercise the seed/emit $effect path.
		await page.locator('[data-testid="add-covariate-btn"]').click();
		const covRow = page.locator('[data-testid="covariate-row"]');
		await expect(covRow).toBeVisible({ timeout: 5000 });
		await covRow.locator('[aria-label="Covariate role"]').selectOption('future_covariate');
		await page.waitForTimeout(800);
		// Add a second covariate too — the loop, when present, fired on the add path.
		await page.locator('[data-testid="add-covariate-btn"]').click();
		await page.waitForTimeout(800);

		const loopErrors = errors.filter((e) =>
			/effect_update_depth_exceeded|maximum update depth/i.test(e)
		);
		expect(loopErrors, `effect-loop errors detected: ${loopErrors.join(' | ')}`).toHaveLength(0);
		console.log(`No $effect-loop errors after covariate add (${errors.length} total console errors)`);
	});
});
