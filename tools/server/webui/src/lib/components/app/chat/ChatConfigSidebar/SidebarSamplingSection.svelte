<script lang="ts">
	import { SlidersHorizontal } from '@lucide/svelte';
	import ConfigSection from './ConfigSection.svelte';
	import { ChevronDown, ChevronRight } from '@lucide/svelte';
	import { settingsStore } from '$lib/stores/settings.svelte';

	let advancedOpen = $state(false);

	let cfg = $derived(settingsStore.config);

	function update(key: string, value: number) {
		settingsStore.updateConfig(key as keyof SettingsConfigType, value as never);
	}

	function parseNum(e: Event, key: string, fallback: number = 0) {
		const v = parseFloat((e.currentTarget as HTMLInputElement).value);
		update(key, isNaN(v) ? fallback : v);
	}

	function parseInt_(e: Event, key: string, fallback: number = 0) {
		const v = parseInt((e.currentTarget as HTMLInputElement).value, 10);
		update(key, isNaN(v) ? fallback : v);
	}
</script>

<ConfigSection
	id="sampling"
	title="Sampling"
	icon={SlidersHorizontal}
	defaultOpen={false}
	badge={`temp ${Number(cfg.temperature).toFixed(2)}`}
	keywords="temperature top_p top_k repeat penalty seed"
>

	<!-- Temperature -->
	<div class="space-y-0.5">
		<div class="flex items-center justify-between">
			<span class="text-[10px] text-muted-foreground">Temperature</span>
			<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
				{Number(cfg.temperature).toFixed(2)}
			</span>
		</div>
		<input
			type="range"
			min="0"
			max="2"
			step="0.01"
			value={cfg.temperature}
			oninput={(e) => parseNum(e, 'temperature', 0.8)}
			class="h-1 w-full cursor-pointer accent-primary"
		/>
	</div>

	<!-- Top-P -->
	<div class="space-y-0.5">
		<div class="flex items-center justify-between">
			<span class="text-[10px] text-muted-foreground">Top-P</span>
			<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
				{Number(cfg.top_p).toFixed(2)}
			</span>
		</div>
		<input
			type="range"
			min="0"
			max="1"
			step="0.01"
			value={cfg.top_p}
			oninput={(e) => parseNum(e, 'top_p', 0.95)}
			class="h-1 w-full cursor-pointer accent-primary"
		/>
	</div>

	<!-- Top-K -->
	<div class="space-y-0.5">
		<div class="flex items-center justify-between">
			<span class="text-[10px] text-muted-foreground">Top-K</span>
			<input
				type="number"
				min="0"
				step="1"
				value={cfg.top_k}
				onchange={(e) => parseInt_(e, 'top_k', 40)}
				class="h-5 w-16 rounded border bg-background px-1.5 text-right text-[10px] tabular-nums"
			/>
		</div>
	</div>

	<!-- Min-P -->
	<div class="space-y-0.5">
		<div class="flex items-center justify-between">
			<span class="text-[10px] text-muted-foreground">Min-P</span>
			<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
				{Number(cfg.min_p).toFixed(2)}
			</span>
		</div>
		<input
			type="range"
			min="0"
			max="1"
			step="0.01"
			value={cfg.min_p}
			oninput={(e) => parseNum(e, 'min_p', 0.05)}
			class="h-1 w-full cursor-pointer accent-primary"
		/>
	</div>

	<!-- Max Tokens -->
	<div class="space-y-0.5">
		<div class="flex items-center justify-between">
			<span class="text-[10px] text-muted-foreground">Max Tokens</span>
			<input
				type="number"
				min="-1"
				step="1"
				value={cfg.max_tokens}
				onchange={(e) => parseInt_(e, 'max_tokens', -1)}
				class="h-5 w-16 rounded border bg-background px-1.5 text-right text-[10px] tabular-nums"
			/>
		</div>
		<p class="text-[9px] text-muted-foreground/70">-1 for unlimited</p>
	</div>

	<!-- Advanced toggle -->
	<button
		type="button"
		class="flex w-full items-center gap-1 pt-1 text-[10px] text-muted-foreground hover:text-foreground"
		onclick={() => (advancedOpen = !advancedOpen)}
	>
		{#if advancedOpen}
			<ChevronDown class="h-3 w-3" />
		{:else}
			<ChevronRight class="h-3 w-3" />
		{/if}
		Advanced
	</button>

	{#if advancedOpen}
		<div class="space-y-1.5 border-l-2 border-muted pl-2">
			<!-- Dynamic Temperature Range -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">DynTemp Range</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.dynatemp_range).toFixed(1)}
					</span>
				</div>
				<input
					type="range"
					min="0"
					max="5"
					step="0.1"
					value={cfg.dynatemp_range}
					oninput={(e) => parseNum(e, 'dynatemp_range', 0)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- Typical-P -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">Typical-P</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.typ_p).toFixed(2)}
					</span>
				</div>
				<input
					type="range"
					min="0"
					max="1"
					step="0.01"
					value={cfg.typ_p}
					oninput={(e) => parseNum(e, 'typ_p', 1.0)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- XTC Probability -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">XTC Prob</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.xtc_probability).toFixed(2)}
					</span>
				</div>
				<input
					type="range"
					min="0"
					max="1"
					step="0.01"
					value={cfg.xtc_probability}
					oninput={(e) => parseNum(e, 'xtc_probability', 0)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- XTC Threshold -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">XTC Thresh</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.xtc_threshold).toFixed(2)}
					</span>
				</div>
				<input
					type="range"
					min="0"
					max="1"
					step="0.01"
					value={cfg.xtc_threshold}
					oninput={(e) => parseNum(e, 'xtc_threshold', 0.1)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- Repeat Penalty -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">Repeat Penalty</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.repeat_penalty).toFixed(2)}
					</span>
				</div>
				<input
					type="range"
					min="0.5"
					max="2"
					step="0.01"
					value={cfg.repeat_penalty}
					oninput={(e) => parseNum(e, 'repeat_penalty', 1.0)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- Repeat Last N -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">Repeat Last N</span>
					<input
						type="number"
						min="0"
						step="1"
						value={cfg.repeat_last_n}
						onchange={(e) => parseInt_(e, 'repeat_last_n', 64)}
						class="h-5 w-16 rounded border bg-background px-1.5 text-right text-[10px] tabular-nums"
					/>
				</div>
			</div>

			<!-- Presence Penalty -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">Presence Pen.</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.presence_penalty).toFixed(2)}
					</span>
				</div>
				<input
					type="range"
					min="-2"
					max="2"
					step="0.01"
					value={cfg.presence_penalty}
					oninput={(e) => parseNum(e, 'presence_penalty', 0)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- Frequency Penalty -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">Frequency Pen.</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.frequency_penalty).toFixed(2)}
					</span>
				</div>
				<input
					type="range"
					min="-2"
					max="2"
					step="0.01"
					value={cfg.frequency_penalty}
					oninput={(e) => parseNum(e, 'frequency_penalty', 0)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- DRY Multiplier -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">DRY Mult.</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.dry_multiplier).toFixed(1)}
					</span>
				</div>
				<input
					type="range"
					min="0"
					max="5"
					step="0.1"
					value={cfg.dry_multiplier}
					oninput={(e) => parseNum(e, 'dry_multiplier', 0)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- DRY Base -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">DRY Base</span>
					<span class="w-8 text-right text-[10px] tabular-nums text-muted-foreground">
						{Number(cfg.dry_base).toFixed(2)}
					</span>
				</div>
				<input
					type="range"
					min="1"
					max="5"
					step="0.05"
					value={cfg.dry_base}
					oninput={(e) => parseNum(e, 'dry_base', 1.75)}
					class="h-1 w-full cursor-pointer accent-primary"
				/>
			</div>

			<!-- DRY Allowed Length -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">DRY Allow Len</span>
					<input
						type="number"
						min="0"
						step="1"
						value={cfg.dry_allowed_length}
						onchange={(e) => parseInt_(e, 'dry_allowed_length', 2)}
						class="h-5 w-16 rounded border bg-background px-1.5 text-right text-[10px] tabular-nums"
					/>
				</div>
			</div>

			<!-- DRY Penalty Last N -->
			<div class="space-y-0.5">
				<div class="flex items-center justify-between">
					<span class="text-[10px] text-muted-foreground">DRY Pen. Last N</span>
					<input
						type="number"
						min="-1"
						step="1"
						value={cfg.dry_penalty_last_n}
						onchange={(e) => parseInt_(e, 'dry_penalty_last_n', -1)}
						class="h-5 w-16 rounded border bg-background px-1.5 text-right text-[10px] tabular-nums"
					/>
				</div>
			</div>
		</div>
	{/if}
</ConfigSection>
