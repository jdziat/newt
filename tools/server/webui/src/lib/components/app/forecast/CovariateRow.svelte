<script lang="ts">
	import { untrack } from 'svelte';
	import { X, AlertTriangle } from '@lucide/svelte';
	import type { ForecastSeries } from '$lib/types/forecast';

	interface Props {
		/** Covariate index (for unique IDs) */
		index: number;
		/** Forecast horizon (to check future[] length for future_covariate) */
		horizon: number;
		/** Called when this covariate row should be removed */
		onRemove: () => void;
		/** Called when the covariate data changes (user edits ONLY — not on mount) */
		onChange: (series: ForecastSeries) => void;
		/**
		 * CONTROLLED: seed the row's internal state from the parent.
		 * Set by ForecastControls when a sample is applied.
		 * The row does NOT emit onChange when seeded — only on actual user edits.
		 */
		value?: ForecastSeries;
	}

	let { index, horizon, onRemove, onChange, value }: Props = $props();

	// ── State ────────────────────────────────────────────────────────────────────
	let role = $state<'past_covariate' | 'future_covariate'>('past_covariate');
	let dtype = $state<'numeric' | 'categorical'>('numeric');
	let covId = $state(`cov-${index + 1}`);
	let valuesText = $state('');
	let futureText = $state('');

	// ── Serialize helpers ─────────────────────────────────────────────────────────
	function serializeValues(vals: (number | string | null)[] | undefined): string {
		if (!vals || vals.length === 0) return '';
		return vals.map((v) => (v === null ? 'null' : String(v))).join('\n');
	}

	// ── Seed from value prop (controlled) ────────────────────────────────────────
	// Runs whenever the parent passes a new `value` (e.g. after applySample).
	// Uses untrack() for writes so Svelte doesn't treat this as circular.
	// Does NOT call onChange — that is reserved for actual user edits.
	// Content signature used to break the feedback loop: when our own emitChange()
	// round-trips the same data back through the parent, re-seeding would reformat the
	// textarea the user is actively editing. Compare by NORMALIZED CONTENT (not raw text)
	// — mirrors SeriesEditor's guard — so the user's whitespace/formatting is preserved
	// while genuine parent-driven changes (e.g. applySample) still seed.
	function contentSig(s: {
		role?: string;
		dtype?: string;
		id?: string;
		values?: (number | string | null)[];
		future?: (number | string | null)[];
	}): string {
		const norm = (vals: (number | string | null)[] | undefined) =>
			(vals ?? []).map((x) => (x === null ? 'null' : String(x))).join(',');
		return [
			s.role === 'future_covariate' ? 'future_covariate' : 'past_covariate',
			s.dtype === 'categorical' ? 'categorical' : 'numeric',
			s.id ?? '',
			norm(s.values),
			norm(s.future)
		].join('|');
	}

	$effect(() => {
		const v = value; // reactive dependency on value prop
		const idx = index; // capture index as reactive dep before entering untrack
		if (!v) return;
		const incoming = contentSig({ ...v, id: v.id ?? `cov-${idx + 1}` });
		const current = untrack(() =>
			contentSig({ role, dtype, id: covId, values: parsedValues, future: parsedFuture })
		);
		if (incoming === current) return; // same content already shown — don't reformat
		untrack(() => {
			role = v.role === 'future_covariate' ? 'future_covariate' : 'past_covariate';
			dtype = v.dtype === 'categorical' ? 'categorical' : 'numeric';
			covId = v.id ?? `cov-${idx + 1}`;
			valuesText = serializeValues(v.values);
			futureText = serializeValues(v.future ?? []);
		});
	});

	// ── Parsed values ─────────────────────────────────────────────────────────────
	function parseValues(text: string, currentDtype: 'numeric' | 'categorical'): (number | string | null)[] {
		if (!text.trim()) return [];
		return text.trim().split(/[\s,;]+/).map((t) => {
			const trimmed = t.trim();
			if (!trimmed || trimmed.toLowerCase() === 'null') return null;
			if (currentDtype === 'categorical') return trimmed; // keep as string
			const n = Number(trimmed);
			return isNaN(n) ? trimmed : n; // numeric: parse or keep as string if un-parseable
		});
	}

	let parsedValues = $derived(parseValues(valuesText, dtype));
	let parsedFuture = $derived(role === 'future_covariate' ? parseValues(futureText, dtype) : []);

	// ── Future length indicator ───────────────────────────────────────────────────
	let futureLengthOk = $derived(
		role !== 'future_covariate' || parsedFuture.length === horizon
	);
	let futureLengthMsg = $derived.by(() => {
		if (role !== 'future_covariate') return '';
		if (parsedFuture.length === 0) return `Provide ${horizon} future values`;
		if (parsedFuture.length !== horizon)
			return `Length ${parsedFuture.length} ≠ horizon ${horizon}`;
		return `${parsedFuture.length} values ✓`;
	});

	// ── Build and emit ────────────────────────────────────────────────────────────
	// Only called from explicit user-input handlers — NOT from $effect on mount.
	// Categorical values are sent as strings (server handles categorical labels).
	function buildSeries(): ForecastSeries {
		return {
			id: covId || `cov-${index + 1}`,
			role,
			dtype,
			values: parsedValues.map((v) => (v === null ? null : v)),
			...(role === 'future_covariate' && parsedFuture.length > 0
				? {
						future: parsedFuture.map((v) => (v === null ? null : v))
					}
				: {})
		};
	}

	function emitChange() {
		untrack(() => onChange(buildSeries()));
	}
</script>

<div class="rounded-md border bg-muted/20 p-3" data-testid="covariate-row">
	<!-- Header row: id + role + dtype + remove -->
	<div class="flex items-center gap-2">
		<input
			type="text"
			class="w-24 rounded border bg-background px-2 py-1 text-xs font-mono placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-ring"
			placeholder="cov-id"
			bind:value={covId}
			oninput={emitChange}
			aria-label="Covariate ID"
		/>

		<select
			class="rounded border bg-background px-1.5 py-1 text-xs focus:outline-none focus:ring-1 focus:ring-ring"
			bind:value={role}
			onchange={emitChange}
			aria-label="Covariate role"
		>
			<option value="past_covariate">past covariate</option>
			<option value="future_covariate">future covariate</option>
		</select>

		<select
			class="rounded border bg-background px-1.5 py-1 text-xs focus:outline-none focus:ring-1 focus:ring-ring"
			bind:value={dtype}
			onchange={emitChange}
			aria-label="Data type"
		>
			<option value="numeric">numeric</option>
			<option value="categorical">categorical</option>
		</select>

		<button
			type="button"
			class="ml-auto rounded p-1 text-muted-foreground hover:text-destructive"
			onclick={onRemove}
			aria-label="Remove covariate"
		>
			<X class="h-3.5 w-3.5" />
		</button>
	</div>

	<!-- Values paste box -->
	<div class="mt-2 flex flex-col gap-1">
		<label for="cov-values-{index}" class="text-[10px] text-muted-foreground">
			Historical values
			{#if dtype === 'categorical'}
				<span class="ml-1 text-[9px]">(strings accepted)</span>
			{/if}
		</label>
		<textarea
			id="cov-values-{index}"
			class="h-16 w-full resize-y rounded border bg-background px-2 py-1 font-mono text-xs placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-ring"
			placeholder={dtype === 'categorical'
				? 'Paste values (strings, comma/newline separated)\ne.g. promo, no-promo, promo'
				: 'Paste values (numbers, comma/newline separated)'}
			bind:value={valuesText}
			oninput={emitChange}
		></textarea>
		{#if parsedValues.length > 0}
			<p class="text-[10px] text-muted-foreground">
				{parsedValues.length} value{parsedValues.length !== 1 ? 's' : ''}
				{#if parsedValues.filter((v) => v === null).length > 0}
					({parsedValues.filter((v) => v === null).length} missing)
				{/if}
			</p>
		{/if}
	</div>

	<!-- Future values (future_covariate only) -->
	{#if role === 'future_covariate'}
		<div class="mt-2 flex flex-col gap-1">
			<div class="flex items-center justify-between">
				<label for="cov-future-{index}" class="text-[10px] text-muted-foreground">
					Future values <span class="font-medium">(must equal horizon = {horizon})</span>
				</label>
				{#if parsedFuture.length > 0}
					<span
						class="text-[10px] {futureLengthOk ? 'text-green-600 dark:text-green-400' : 'text-amber-600 dark:text-amber-400'}"
					>
						{futureLengthMsg}
					</span>
				{/if}
			</div>
			<textarea
				id="cov-future-{index}"
				class="h-16 w-full resize-y rounded border bg-background px-2 py-1 font-mono text-xs placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-ring
					{!futureLengthOk && parsedFuture.length > 0 ? 'border-amber-400' : ''}"
				placeholder={`Paste ${horizon} future values (for the forecast horizon)`}
				bind:value={futureText}
				oninput={emitChange}
			></textarea>
			{#if !futureLengthOk && parsedFuture.length > 0}
				<div class="flex items-center gap-1 text-[10px] text-amber-600 dark:text-amber-400">
					<AlertTriangle class="h-3 w-3 shrink-0" />
					{futureLengthMsg}
				</div>
			{/if}
		</div>
	{/if}
</div>
