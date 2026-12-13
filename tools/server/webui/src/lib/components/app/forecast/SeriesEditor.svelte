<script lang="ts">
	import { untrack } from 'svelte';

	/**
	 * SeriesEditor — three-tab series input: Paste / CSV / Sample
	 *
	 * CONTROLLED: pass `value` to seed the editor from parent state (e.g. after
	 * applySample). The editor emits `onSeriesChange` only on actual user edits —
	 * NOT on mount or when `value` is applied.
	 */
	interface Props {
		seriesId?: string;
		/** Optional seed values from parent — displayed in the Paste tab. */
		value?: (number | null)[];
		onSeriesChange: (values: (number | null)[], id: string) => void;
	}

	let { seriesId = 'series-1', value, onSeriesChange }: Props = $props();

	type Tab = 'paste' | 'csv';
	let activeTab = $state<Tab>('paste');

	// ── Paste tab ────────────────────────────────────────────────────────────────
	let pasteText = $state('');
	let parsedValues = $state<(number | null)[]>([]);
	let parseError = $state<string | null>(null);

	// ── Seed from value prop (controlled) ────────────────────────────────────────
	// When the parent passes new values (e.g. via applySample), update the paste
	// tab display WITHOUT emitting onSeriesChange — only user edits should emit.
	$effect(() => {
		const v = value;
		if (!v) return;
		// Compare by content to break the feedback loop when our own onSeriesChange
		// triggers a parent re-render which passes the same values back.
		const newStr = v.map((x) => (x === null ? 'null' : String(x))).join(',');
		const curStr = untrack(() =>
			parsedValues.map((x) => (x === null ? 'null' : String(x))).join(',')
		);
		if (newStr === curStr) return;
		untrack(() => {
			parsedValues = v.slice();
			pasteText = v.map((x) => (x === null ? 'null' : String(x))).join('\n');
			activeTab = 'paste';
		});
	});

	function parsePaste(text: string): (number | null)[] {
		if (!text.trim()) return [];
		// Split by newlines, commas, semicolons, or whitespace
		const tokens = text.trim().split(/[\s,;]+/);
		return tokens.map((t) => {
			const trimmed = t.trim();
			if (!trimmed || trimmed.toLowerCase() === 'null' || trimmed === '') return null;
			const n = Number(trimmed);
			return isNaN(n) ? null : n;
		});
	}

	function handlePasteInput() {
		parseError = null;
		try {
			parsedValues = parsePaste(pasteText);
			onSeriesChange(parsedValues, seriesId);
		} catch (e) {
			parseError = e instanceof Error ? e.message : 'Parse error';
		}
	}

	// ── CSV tab ──────────────────────────────────────────────────────────────────
	let csvText = $state('');
	let csvError = $state<string | null>(null);

	function parseCSV(text: string): (number | null)[] {
		if (!text.trim()) return [];
		const lines = text.trim().split(/\r?\n/);
		const vals: (number | null)[] = [];
		for (const line of lines) {
			// Take the first non-empty column
			const cols = line.split(',');
			const first = cols[0]?.trim() ?? '';
			if (!first) continue;
			const n = Number(first);
			vals.push(isNaN(n) ? null : n);
		}
		return vals;
	}

	function handleCSVInput() {
		csvError = null;
		try {
			const vals = parseCSV(csvText);
			if (vals.length > 0) {
				parsedValues = vals;
				onSeriesChange(vals, seriesId);
			}
		} catch (e) {
			csvError = e instanceof Error ? e.message : 'CSV parse error';
		}
	}

	// ── Samples (inline) — seeded for determinism, no Math.random() ──────────────
	import { sineWithTrend, multiSeriesRandomWalk } from '$lib/utils/forecast-sample-gen';

	const SAMPLES: { name: string; values: number[] }[] = [
		{
			name: 'Sine + trend (24 pts)',
			values: sineWithTrend({
				n: 24,
				base: 10,
				slope: 0.15,
				amplitude: 6,
				period: 12,
				noiseStd: 0.8,
				seed: 1
			})
		},
		{
			name: 'Integers 1–24',
			values: Array.from({ length: 24 }, (_, i) => i + 1)
		},
		{
			name: 'Seeded walk (48 pts)',
			values: multiSeriesRandomWalk({ nSeries: 1, n: 48, stepStd: 1.5, seed: 99 })[0].values
		}
	];

	function applySample(sample: { name: string; values: number[] }) {
		parsedValues = sample.values;
		pasteText = sample.values.join('\n');
		activeTab = 'paste';
		onSeriesChange(sample.values, seriesId);
	}
</script>

<div class="flex flex-col gap-2">
	<!-- Tab selector -->
	<div class="flex gap-0.5 rounded-md bg-muted/60 p-0.5 text-xs">
		{#each ['paste', 'csv'] as Tab[] as tab}
			<button
				type="button"
				class="flex-1 rounded px-2 py-1 transition-colors
					{activeTab === tab
					? 'bg-background font-medium shadow-sm'
					: 'text-muted-foreground hover:text-foreground'}"
				onclick={() => (activeTab = tab)}
			>
				{tab === 'paste' ? 'Paste' : 'CSV'}
			</button>
		{/each}
	</div>

	<!-- Paste tab -->
	{#if activeTab === 'paste'}
		<textarea
			class="h-28 w-full resize-y rounded-md border bg-background px-3 py-2 font-mono text-xs placeholder:text-muted-foreground focus:ring-1 focus:ring-ring focus:outline-none"
			placeholder="Paste values (one per line, or comma-separated)&#10;e.g. 1.2, 3.4, 5.6&#10;or null for missing"
			bind:value={pasteText}
			oninput={handlePasteInput}
		></textarea>
		{#if parseError}
			<p class="text-xs text-destructive">{parseError}</p>
		{/if}

		<!-- Quick samples -->
		<div class="flex flex-col gap-1">
			<p class="text-[10px] text-muted-foreground">Quick samples:</p>
			<div class="flex flex-wrap gap-1">
				{#each SAMPLES as sample}
					<button
						type="button"
						class="rounded border px-2 py-0.5 text-[10px] text-muted-foreground hover:border-primary hover:text-foreground"
						onclick={() => applySample(sample)}
					>
						{sample.name}
					</button>
				{/each}
			</div>
		</div>
	{/if}

	<!-- CSV tab -->
	{#if activeTab === 'csv'}
		<textarea
			class="h-28 w-full resize-y rounded-md border bg-background px-3 py-2 font-mono text-xs placeholder:text-muted-foreground focus:ring-1 focus:ring-ring focus:outline-none"
			placeholder="Paste a single CSV column&#10;(first value per row is used)&#10;&#10;1.2&#10;3.4&#10;5.6"
			bind:value={csvText}
			oninput={handleCSVInput}
		></textarea>
		{#if csvError}
			<p class="text-xs text-destructive">{csvError}</p>
		{/if}
	{/if}

	<!-- Parsed length badge -->
	{#if parsedValues.length > 0}
		<p class="text-[11px] text-muted-foreground">
			Parsed <span class="font-medium text-foreground">{parsedValues.length}</span>
			point{parsedValues.length !== 1 ? 's' : ''}
			{#if parsedValues.filter((v) => v === null).length > 0}
				({parsedValues.filter((v) => v === null).length} missing)
			{/if}
		</p>
	{/if}
</div>
