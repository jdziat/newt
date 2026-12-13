<script lang="ts">
	import { X, Tag } from '@lucide/svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import { Badge } from '$lib/components/ui/badge';

	/**
	 * FREE-FORM LABELS, ADDED ONE AT A TIME.
	 *
	 * A comma-separated text field was the cheap version and it loses to a
	 * chip list on the thing that matters: seeing what is already there. The
	 * labels a user has applied are the whole point of applying them, and a
	 * string in a box hides them among their own separators.
	 *
	 * Enter commits, Backspace on an empty field removes the last one, and a
	 * duplicate is silently dropped rather than refused, because adding a label
	 * that is already there is a no-op the user meant.
	 */
	interface Props {
		labels: string[];
		onChange: (labels: string[]) => void;
		disabled?: boolean;
		placeholder?: string;
		/** Labels already in use elsewhere, offered as a datalist. */
		suggestions?: string[];
	}

	let {
		labels,
		onChange,
		disabled = false,
		placeholder = 'Add a label',
		suggestions = []
	}: Props = $props();

	let draft = $state('');
	const listId = `labels-${Math.random().toString(36).slice(2, 9)}`;

	function commit() {
		const value = draft.trim();
		draft = '';
		if (!value) return;
		if (labels.some((l) => l.toLowerCase() === value.toLowerCase())) return;
		onChange([...labels, value].slice(0, 12));
	}

	function remove(label: string) {
		onChange(labels.filter((l) => l !== label));
	}

	function onKeydown(event: KeyboardEvent) {
		if (event.key === 'Enter') {
			event.preventDefault();
			commit();
		} else if (event.key === 'Backspace' && draft === '' && labels.length > 0) {
			remove(labels[labels.length - 1]);
		}
	}
</script>

<div class="space-y-1.5" data-testid="label-editor">
	{#if labels.length > 0}
		<div class="flex flex-wrap gap-1">
			{#each labels as label (label)}
				<Badge variant="secondary" class="h-5 gap-1 pl-1.5 pr-1 text-[11px] font-normal">
					<Tag class="h-2.5 w-2.5" />
					{label}
					{#if !disabled}
						<button
							type="button"
							class="rounded-sm hover:text-destructive"
							aria-label="Remove label {label}"
							data-testid="label-remove"
							onclick={() => remove(label)}
						>
							<X class="h-3 w-3" />
						</button>
					{/if}
				</Badge>
			{/each}
		</div>
	{/if}

	{#if !disabled}
		<Input
			bind:value={draft}
			{placeholder}
			list={suggestions.length ? listId : undefined}
			class="h-8 text-xs"
			aria-label="Add a label"
			data-testid="label-input"
			onkeydown={onKeydown}
			onblur={commit}
		/>
		{#if suggestions.length}
			<datalist id={listId}>
				{#each suggestions as s (s)}
					<option value={s}></option>
				{/each}
			</datalist>
		{/if}
	{/if}
</div>
