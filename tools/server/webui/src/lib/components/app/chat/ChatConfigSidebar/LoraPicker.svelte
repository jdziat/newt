<script lang="ts">
	import { Check, ChevronDown } from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import Input from '$lib/components/ui/input/input.svelte';
	import * as Popover from '$lib/components/ui/popover';

	/**
	 * PICKING AN ADAPTER OUT OF A LIST THAT IS TOO LONG TO READ.
	 *
	 * A datalist was the cheap version and it read badly: 10px text and no way
	 * to see how many there were.
	 *
	 * ONE SEARCH BOX, NOT TWO. The field you type a path into is the field that
	 * filters the list, because two inputs for one list is a question about
	 * which one is live. And the list SCROLLS rather than paginating: paying
	 * three controls to avoid a scrollbar treats a scrollbar as a defect.
	 *
	 * A typed path that matches nothing is still accepted, because a host can
	 * hold an adapter the registry has not listed.
	 */
	interface Option {
		id: string;
	}

	interface Props {
		options: Option[];
		/** The current text. Bound, so typing a path still works. */
		value: string;
		placeholder?: string;
		disabled?: boolean;
		onSelect?: (id: string) => void;
	}

	let {
		options,
		value = $bindable(),
		placeholder = 'Adapter path or name',
		disabled = false,
		onSelect
	}: Props = $props();

	let open = $state(false);

	let filtered = $derived(
		value.trim()
			? options.filter((o) => o.id.toLowerCase().includes(value.trim().toLowerCase()))
			: options
	);

	function choose(id: string) {
		value = id;
		onSelect?.(id);
		open = false;
	}

	function short(id: string) {
		return id.split('/').pop() ?? id;
	}

	/** The directory, which is the only thing telling two same-named files apart. */
	function where(id: string) {
		const parts = id.split('/');
		parts.pop();
		return parts.length ? parts.slice(-2).join('/') : '';
	}
</script>

<div class="flex gap-1.5">
	<Input
		bind:value
		{placeholder}
		{disabled}
		class="h-9 min-w-0 flex-1 text-sm"
		aria-label="Adapter path"
	/>

	<Popover.Root bind:open>
		<Popover.Trigger>
			{#snippet child({ props })}
				<Button
					{...props}
					variant="outline"
					size="icon"
					class="h-9 w-9 shrink-0"
					{disabled}
					aria-label="Browse adapters on this host"
					data-testid="lora-browse"
				>
					<ChevronDown class="h-4 w-4" />
				</Button>
			{/snippet}
		</Popover.Trigger>

		<Popover.Content class="w-80 p-0" align="end" side="left">
			{#if filtered.length === 0}
				<p class="px-3 py-6 text-center text-sm text-muted-foreground">
					{options.length === 0
						? 'No adapters on this host'
						: `Nothing matches "${value.trim()}"`}
				</p>
			{:else}
				<div class="flex items-center justify-between border-b px-3 py-1.5">
					<span class="text-xs text-muted-foreground" data-testid="lora-count">
						{filtered.length === options.length
							? `${options.length} on this host`
							: `${filtered.length} of ${options.length}`}
					</span>
					<span class="text-xs text-muted-foreground/70">type to filter</span>
				</div>
				<ul class="max-h-64 overflow-y-auto py-1" data-testid="lora-options">
					{#each filtered as option (option.id)}
						<li>
							<button
								type="button"
								class="flex w-full items-start gap-2 px-3 py-2 text-left hover:bg-accent hover:text-accent-foreground"
								onclick={() => choose(option.id)}
							>
								<Check
									class="mt-0.5 h-4 w-4 shrink-0 {value === option.id ? 'opacity-100' : 'opacity-0'}"
								/>
								<span class="min-w-0 flex-1">
									<span class="block truncate text-sm">{short(option.id)}</span>
									{#if where(option.id)}
										<span class="block truncate text-xs text-muted-foreground">
											{where(option.id)}
										</span>
									{/if}
								</span>
							</button>
						</li>
					{/each}
				</ul>
			{/if}
		</Popover.Content>
	</Popover.Root>
</div>
