import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

// Phase 4 polish items that are cheap to regress and expensive to notice:
// a legend that goes back to being a bare dot, a Cancel button that becomes
// the loudest thing on the page again, a console that starts talking on every
// healthy boot. Each block names the finding it closes and the bite that
// catches its reversal.

// ── P3-4 — CONSOLE NOISE ON 100 % OF LOADS ─────────────────────────────────
//
// Both reviewers hit this: `Server running in ROUTER mode` and
// `No server defaults available` on every single page load, neither of them a
// fault, both of them warnings. A console that talks during a healthy boot is
// a console nobody reads when something actually breaks.
//
// THE BITE: put either log back and the store under test speaks during a
// perfectly ordinary boot, which is what these assert cannot happen.
describe('P3-4 — a healthy boot is silent', () => {
	let spies: ReturnType<typeof vi.spyOn>[] = [];
	let heard: string[] = [];

	beforeEach(() => {
		heard = [];
		spies = (['log', 'info', 'warn'] as const).map((level) =>
			vi.spyOn(console, level).mockImplementation((...args: unknown[]) => {
				heard.push(args.map(String).join(' '));
			})
		);
	});

	afterEach(() => {
		for (const s of spies) s.mockRestore();
	});

	it('detecting the server role says nothing', async () => {
		const { serverStore } = await import('$lib/stores/server.svelte');
		// The private detector runs off /props; drive it the way boot does.
		(serverStore as unknown as { detectRole: (p: unknown) => void }).detectRole?.({
			role: 'router'
		});
		expect(
			heard.filter((m) => /ROUTER mode|MODEL mode/i.test(m)),
			'the router-mode banner is back on every load'
		).toEqual([]);
	});

	it('a server with no generation defaults is not a warning', async () => {
		const { settingsStore } = await import('$lib/stores/settings.svelte');
		settingsStore?.syncWithServerDefaults?.();
		expect(
			heard.filter((m) => /No server defaults/i.test(m)),
			'a router host has no defaults to publish — that is correct, not a warning'
		).toEqual([]);
	});

	it('the source carries no unconditional boot logging', async () => {
		// Belt and braces on the two named strings, since the stores above may
		// short-circuit before reaching the removed lines on some servers.
		const sources = import.meta.glob('/src/lib/stores/{server,settings,lora}.svelte.ts', {
			query: '?raw',
			import: 'default',
			eager: true
		}) as Record<string, string>;
		const joined = Object.values(sources).join('\n');
		expect(joined).not.toContain('Server running in');
		expect(joined).not.toContain('No server defaults available');
		expect(joined).not.toContain("console.warn('LoRA fetch:'");
	});
});

// ── P3-3 — CANCEL WAS THE LOUDEST THING ON THE PAGE ────────────────────────
//
// "Cancel is the most visually dominant element on the page for three minutes."
// A solid destructive block, size lg, while the user waits for the thing they
// asked for. It has to stay findable and stay one click; it does not have to
// shout.
//
// THE BITE: restore `variant="destructive"` and the first assertion fails.
// Shrink it, move it behind a menu, or drop the word "Cancel" and the rest do.
describe('P3-3 — Cancel is present without dominating', () => {
	it('the form Cancel is no longer a solid destructive block', async () => {
		const sources = import.meta.glob(
			'/src/lib/components/app/{image/ImageScreen/ImageGenerationForm,video/VideoScreen/VideoGenerationForm}.svelte',
			{ query: '?raw', import: 'default', eager: true }
		) as Record<string, string>;

		const files = Object.entries(sources);
		expect(files.length, 'both generation forms must be covered').toBe(2);

		for (const [name, src] of files) {
			const cancelBlock = src.slice(src.indexOf('data-testid="cancel-generation"'));
			expect(cancelBlock.length, `${name}: no cancel control found`).toBeGreaterThan(0);
			const decl = cancelBlock.slice(0, cancelBlock.indexOf('</Button>'));
			expect(decl, `${name}: Cancel is a solid destructive block again`).not.toContain(
				'variant="destructive"'
			);
			// Still unmistakably the cancel: named, and still full width so it is
			// not harder to hit than it was.
			expect(decl).toContain('Cancel');
			expect(decl).toContain('w-full');
		}
	});

	it('the activity bar Cancel has a name and is not a bare icon twin of the toggle', async () => {
		const src = (
			import.meta.glob('/src/lib/components/app/generation/GenerationActivityBar.svelte', {
				query: '?raw',
				import: 'default',
				eager: true
			}) as Record<string, string>
		)['/src/lib/components/app/generation/GenerationActivityBar.svelte'];

		expect(src).toContain('aria-label="Cancel generation"');
		expect(src).toContain('data-testid="activity-cancel"');
		// The expand toggle sat beside it with the same variant, size and colour
		// and no name at all — two controls with very different consequences,
		// rendered identically.
		expect(src).toMatch(/aria-label=\{activityStore\.isExpanded/);
	});
});

// ── P3-2 — THE LOAD-STATE DOT HAD NO LEGEND ────────────────────────────────
//
// A green dot with an architecture string beside it. Nothing said what green
// meant, and its grey counterpart in the model list had neither a legend nor a
// tooltip.
//
// THE BITE: take the word out and the dot is unreadable again; move it into a
// `title` and the second assertion fails, because hover is not a place to keep
// meaning.
describe('P3-2 — the load-state dot reads', () => {
	it('the sidebar dot is accompanied by words on the page', async () => {
		const src = (
			import.meta.glob('/src/lib/components/app/diffusion/DiffusionModelSidebar.svelte', {
				query: '?raw',
				import: 'default',
				eager: true
			}) as Record<string, string>
		)['/src/lib/components/app/diffusion/DiffusionModelSidebar.svelte'];

		const block = src.slice(src.indexOf('data-testid="model-load-state"'));
		const row = block.slice(0, block.indexOf('</div>'));
		expect(row, 'the dot lost its reading').toContain('Resident');
		expect(row).toContain('bg-green-500');
		// Not a tooltip-only legend.
		expect(row).not.toMatch(/title="[^"]*[Rr]esident/);
	});

	it('the not-loaded dot is no longer the only one with nothing to say', async () => {
		const src = (
			import.meta.glob('/src/lib/components/app/models/ModelsSelector.svelte', {
				query: '?raw',
				import: 'default',
				eager: true
			}) as Record<string, string>
		)['/src/lib/components/app/models/ModelsSelector.svelte'];

		expect(src).toContain('aria-label="Not loaded"');
		expect(src).toContain('Not loaded — selecting this model loads it');
		// The loaded dot's tooltip named the ACTION, not the state.
		expect(src).toContain('Loaded and resident');
	});
});

// ── P3-7 — COLLECTIONS RENDERED THE SAME EMPTY STATE TWICE ─────────────────
//
// Two panes, one condition, the same sentence in both — which reads as a
// rendering fault — and no create control in either, while the only one lives
// in a sidebar that a narrow viewport collapses away.
//
// THE BITE: reinstate the duplicate heading and the first assertion fails;
// remove the create action and the second does.
describe('P3-7 — Collections says one thing, and offers the action', () => {
	const src = (
		import.meta.glob(
			'/src/lib/components/app/collections/CollectionsWorkbench/CollectionsWorkbench.svelte',
			{ query: '?raw', import: 'default', eager: true }
		) as Record<string, string>
	)['/src/lib/components/app/collections/CollectionsWorkbench/CollectionsWorkbench.svelte'];

	it('does not print the same empty-state sentence twice', () => {
		const occurrences = src.split('Select or create a collection').length - 1;
		expect(occurrences, 'the doubled empty state is back').toBe(0);
	});

	it('offers a way to create one from the empty state', () => {
		expect(src).toContain('data-testid="empty-state-new-collection"');
		// Driving the sidebar's own button, not a second dialog: one create path,
		// so the two cannot drift in what they validate.
		expect(src).toContain('new-collection-btn');
	});
});

// ── P3-8 — THE TRAINING PAGE'S NATIVE SELECTS ──────────────────────────────
//
// Raw `<select>` elements beside custom-styled inputs: the OS widget in the
// middle of the app's own vocabulary, on the one surface that already looked
// least finished.
//
// THE BITE: reintroduce a native `<select>` in either file and this fails.
describe('P3-8 — training uses the app’s own select', () => {
	it('no native <select> survives on the training surface', () => {
		const sources = import.meta.glob(
			'/src/lib/components/app/training/{TrainingJobForm,TrainingHistoryTable}.svelte',
			{ query: '?raw', import: 'default', eager: true }
		) as Record<string, string>;

		expect(Object.keys(sources).length).toBe(2);
		for (const [name, src] of Object.entries(sources)) {
			expect(src, `${name} still renders a native <select>`).not.toMatch(/<select[\s>]/);
			expect(src).toContain('Select.Root');
		}
	});
});

// ── P3-9 — THREE UNEXPLAINED "None" DROPDOWNS ──────────────────────────────
//
// LoRA, ControlNet and IP-Adapter, each a dropdown reading "None", with nothing
// saying what any of them does — so "None" could not be told apart from broken.
//
// THE BITE: delete a description and the count drops.
describe('P3-9 — the adapter controls explain themselves', () => {
	it('LoRA, ControlNet, IP-Adapter and VAE each carry a description', () => {
		const src = (
			import.meta.glob('/src/lib/components/app/diffusion/DiffusionModelSidebar.svelte', {
				query: '?raw',
				import: 'default',
				eager: true
			}) as Record<string, string>
		)['/src/lib/components/app/diffusion/DiffusionModelSidebar.svelte'];

		for (const phrase of [
			'weight patches',
			'Guides composition',
			'Carries style',
			'Decodes latents'
		]) {
			expect(src, `no explanation for the control described by "${phrase}"`).toContain(phrase);
		}
	});

	it('says WHY a control is disabled rather than just disabling it', () => {
		const src = (
			import.meta.glob('/src/lib/components/app/diffusion/DiffusionModelSidebar.svelte', {
				query: '?raw',
				import: 'default',
				eager: true
			}) as Record<string, string>
		)['/src/lib/components/app/diffusion/DiffusionModelSidebar.svelte'];

		expect(src).toContain('No ControlNet models are installed');
		expect(src).toContain('No IP-Adapter models are installed');
	});
});

// ── THE 390 px HEADING OVERLAP, FILED BY PHASE 3 ───────────────────────────
//
// The layout's floating mode-sidebar trigger is parked at (16px, 16px) below
// `md`, because every `left-` override on it carries an `md:` prefix and its
// suppression rule was conditioned on `isDesktop`. The image and video headings
// start at the same 16px, so it sat over the first two characters of "Video
// Generation".
//
// THE BITE: put `isDesktop` back into the suppression condition and this fails.
// It is asserted against the source because the collision is a layout property
// of a route-level component, and a jsdom render has no layout.
describe('the 390 px heading overlap', () => {
	const src = (
		import.meta.glob('/src/routes/+layout.svelte', {
			query: '?raw',
			import: 'default',
			eager: true
		}) as Record<string, string>
	)['/src/routes/+layout.svelte'];

	it('suppresses the floating trigger on image and video at every width', () => {
		const guard = src.slice(src.indexOf('<Sidebar.Trigger') - 400, src.indexOf('<Sidebar.Trigger'));
		expect(guard).toContain('isImageRoute || isVideoRoute');
		expect(
			guard,
			'the suppression is gated on isDesktop again, so the trigger returns to 390 px'
		).toMatch(/isDesktop \|\| isImageRoute \|\| isVideoRoute/);
	});

	it('keeps it on the surfaces where it is the only way to reach the sidebar', () => {
		// Forecast, collections, training and models have no mobile drawer opener
		// of their own; suppressing it there would trade a cosmetic overlap for
		// four unreachable surfaces.
		expect(src).toContain('ModelSidebarDrawer');
		expect(src).not.toMatch(/!\(!sidebarOpen && workbenchOwnsHeader\)\s*\}/);
	});

	it('the rail width constant and the layout offsets agree', async () => {
		const railSrc = (
			import.meta.glob('/src/lib/components/app/navigation/AppRail.svelte', {
				query: '?raw',
				import: 'default',
				eager: true
			}) as Record<string, string>
		)['/src/lib/components/app/navigation/AppRail.svelte'];

		// The <nav> element's own width, not the first `w-[Npx]` in the file --
		// the links inside it declare their own.
		const railWidth = railSrc.match(/<nav[\s\S]*?w-\[(\d+)px\]/)?.[1];
		expect(railWidth, 'the rail no longer declares a width').toBeTruthy();
		expect(src).toContain(`const RAIL_WIDTH = ${railWidth};`);
		expect(src).toContain(`md:left-[${railWidth}px]`);
	});
});
