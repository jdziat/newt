<script lang="ts">
	import { X, Beaker } from '@lucide/svelte';
	import { TrainingService } from '$lib/services/training';
	import type { TrainingJobParams, TrainingSweep } from '$lib/types/training';

	interface SweepParamRow {
		key: string;
		label: string;
		mode: 'fixed' | 'sweep';
		fixedValue: string;
		sweepValues: string;
	}

	interface Props {
		baseParams: Partial<TrainingJobParams>;
		onSubmit: (sweep: TrainingSweep) => void;
		onCancel: () => void;
	}

	let { baseParams, onSubmit, onCancel }: Props = $props();

	let submitting = $state(false);
	let error = $state<string | null>(null);

	// Define sweepable params with labels and defaults from baseParams
	let paramRows = $state<SweepParamRow[]>([
		{
			key: 'learning_rate',
			label: 'Learning Rate',
			mode: 'fixed',
			fixedValue: String(baseParams.learning_rate ?? 1e-5),
			sweepValues: '1e-5, 3e-5, 1e-4'
		},
		{
			key: 'lora_rank',
			label: 'LoRA Rank',
			mode: 'fixed',
			fixedValue: String(baseParams.lora_rank ?? 16),
			sweepValues: '8, 16, 32'
		},
		{
			key: 'lora_alpha',
			label: 'LoRA Alpha',
			mode: 'fixed',
			fixedValue: String(baseParams.lora_alpha ?? 0),
			sweepValues: '0, 16, 32'
		},
		{
			key: 'n_epochs',
			label: 'Epochs',
			mode: 'fixed',
			fixedValue: String(baseParams.epochs ?? 2),
			sweepValues: '1, 2, 3'
		},
		{
			key: 'weight_decay',
			label: 'Weight Decay',
			mode: 'fixed',
			fixedValue: String(baseParams.weight_decay ?? 0),
			sweepValues: '0, 0.01, 0.1'
		},
		{
			key: 'warmup_steps',
			label: 'Warmup Steps',
			mode: 'fixed',
			fixedValue: String(baseParams.warmup_steps ?? 0),
			sweepValues: '0, 50, 100'
		}
	]);

	// Parse comma-separated values into number array
	function parseValues(input: string): number[] {
		return input
			.split(',')
			.map((v) => v.trim())
			.filter((v) => v.length > 0)
			.map((v) => Number(v))
			.filter((v) => !isNaN(v));
	}

	// Count total jobs from cartesian product of all sweep params
	let totalJobs = $derived.by(() => {
		let count = 1;
		for (const row of paramRows) {
			if (row.mode === 'sweep') {
				const vals = parseValues(row.sweepValues);
				if (vals.length > 0) count *= vals.length;
			}
		}
		return count;
	});

	let hasSweepParams = $derived(paramRows.some((r) => r.mode === 'sweep'));

	function toggleMode(index: number) {
		const row = paramRows[index];
		paramRows[index] = {
			...row,
			mode: row.mode === 'fixed' ? 'sweep' : 'fixed'
		};
	}

	async function handleSubmit() {
		if (!hasSweepParams) {
			error = 'At least one parameter must be set to Sweep mode';
			return;
		}

		if (totalJobs > 100) {
			error = `Too many combinations (${totalJobs}). Maximum is 100.`;
			return;
		}

		submitting = true;
		error = null;

		try {
			// Build sweep_params from rows in sweep mode
			const sweep_params: Record<string, number[]> = {};
			for (const row of paramRows) {
				if (row.mode === 'sweep') {
					const vals = parseValues(row.sweepValues);
					if (vals.length === 0) {
						error = `${row.label}: no valid values provided`;
						submitting = false;
						return;
					}
					sweep_params[row.key] = vals;
				}
			}

			// Build base_params — merge fixed sweep params into baseParams
			const base_params: Record<string, unknown> = { ...baseParams };
			// Add hyperparameters that are in fixed mode
			for (const row of paramRows) {
				if (row.mode === 'fixed') {
					const val = Number(row.fixedValue);
					if (!isNaN(val)) {
						if (row.key === 'n_epochs') {
							base_params['epochs'] = val;
						} else {
							base_params[row.key] = val;
						}
					}
				}
			}

			const sweep = await TrainingService.createSweep({
				base_params: base_params as Partial<TrainingJobParams>,
				sweep_params
			});
			onSubmit(sweep);
		} catch (e) {
			error = e instanceof Error ? e.message : 'Failed to create sweep';
		} finally {
			submitting = false;
		}
	}
</script>

<div class="rounded-lg border bg-card p-4 space-y-4">
	<div class="flex items-center justify-between">
		<div class="flex items-center gap-2">
			<Beaker class="h-4 w-4 text-primary" />
			<h3 class="text-sm font-semibold">Hyperparameter Sweep</h3>
		</div>
		<button
			type="button"
			class="inline-flex items-center rounded p-1 text-muted-foreground hover:bg-accent hover:text-foreground"
			onclick={onCancel}
		>
			<X class="h-4 w-4" />
		</button>
	</div>

	<p class="text-xs text-muted-foreground">
		Toggle parameters between Fixed (single value) and Sweep (multiple values to try).
		All sweep combinations are tested as separate training jobs.
	</p>

	<!-- Parameter rows -->
	<div class="space-y-2">
		{#each paramRows as row, idx (row.key)}
			<div class="flex items-center gap-3 rounded border bg-background/50 px-3 py-2">
				<!-- Label -->
				<span class="w-28 text-xs font-medium shrink-0">{row.label}</span>

				<!-- Toggle -->
				<button
					type="button"
					class="rounded px-2 py-0.5 text-[10px] font-medium shrink-0 {row.mode === 'sweep'
						? 'bg-primary/10 text-primary'
						: 'bg-muted text-muted-foreground'}"
					onclick={() => toggleMode(idx)}
				>
					{row.mode === 'sweep' ? 'Sweep' : 'Fixed'}
				</button>

				<!-- Input -->
				{#if row.mode === 'fixed'}
					<input
						type="text"
						bind:value={row.fixedValue}
						class="flex-1 rounded border bg-background px-2 py-1 text-xs tabular-nums"
						placeholder="Value"
					/>
				{:else}
					<input
						type="text"
						bind:value={row.sweepValues}
						class="flex-1 rounded border bg-background px-2 py-1 text-xs tabular-nums border-primary/30"
						placeholder="Comma-separated values (e.g., 1e-5, 3e-5, 1e-4)"
					/>
					<span class="text-[10px] text-muted-foreground shrink-0">
						{parseValues(row.sweepValues).length} values
					</span>
				{/if}
			</div>
		{/each}
	</div>

	{#if error}
		<div class="rounded border border-destructive/50 bg-destructive/10 p-2 text-xs text-destructive">
			{error}
		</div>
	{/if}

	<!-- Footer -->
	<div class="flex items-center justify-between border-t pt-3">
		<div class="text-xs text-muted-foreground">
			{#if hasSweepParams}
				Will create <span class="font-semibold text-foreground">{totalJobs}</span> jobs
				{#if totalJobs > 100}
					<span class="text-destructive"> (max 100)</span>
				{/if}
			{:else}
				Select at least one parameter to sweep
			{/if}
		</div>
		<div class="flex gap-2">
			<button
				type="button"
				class="rounded border px-3 py-1.5 text-xs text-muted-foreground hover:bg-accent"
				onclick={onCancel}
			>
				Cancel
			</button>
			<button
				type="button"
				class="rounded bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
				onclick={handleSubmit}
				disabled={submitting || !hasSweepParams || totalJobs > 100}
			>
				{#if submitting}
					Creating...
				{:else}
					Create Sweep
				{/if}
			</button>
		</div>
	</div>
</div>
