<script lang="ts">
	import { RemoveButton } from '$lib/components/app';

	interface Props {
		id: string;
		name: string;
		preview: string;
		readonly?: boolean;
		onRemove?: (id: string) => void;
		onClick?: (event?: MouseEvent) => void;
		class?: string;
		// Customizable size props
		width?: string;
		height?: string;
		imageClass?: string;
		/**
		 * SHOW THE NAME UNDER THE PICTURE.
		 *
		 * The name is only an alt attribute everywhere else, which is right for a
		 * single upload. When an agent turn renders three variants and labels
		 * them, three anonymous tiles in a row give the reader no way to tell
		 * which label the prose is talking about, or which one is the keyframe.
		 */
		showName?: boolean;
		/**
		 * THE PICTURE IS THE POINT, so one of them fills the column.
		 *
		 * Height-locked sizing (h-80, w-auto) rendered a 2:3 poster at 219px in a
		 * 767px card, smaller than the checklist text above it, and punished a
		 * portrait result while rewarding a landscape one. Sizing by width
		 * instead lets the aspect ratio decide the height, and object-contain
		 * shows the whole frame rather than cropping it.
		 */
		fill?: boolean;
	}

	let {
		id,
		name,
		preview,
		readonly = false,
		onRemove,
		onClick,
		class: className = '',
		// Default to small size for form previews
		width = 'w-auto',
		height = 'h-16',
		imageClass = '',
		showName = false,
		fill = false
	}: Props = $props();

	let sizing = $derived(
		fill ? 'w-full h-auto max-w-[28rem] object-contain' : `${height} ${width} object-cover`
	);

	/** The label the model gave it, without the .png the store appends. */
	let caption = $derived(name.replace(/\.png$/i, ''));
</script>

<div
	class="group relative overflow-hidden rounded-lg bg-muted shadow-lg dark:border dark:border-muted {className}"
>
	{#if onClick}
		<button
			type="button"
			class="block h-full w-full rounded-lg focus:ring-2 focus:ring-primary focus:ring-offset-2 focus:outline-none"
			onclick={onClick}
			aria-label="Preview {name}"
		>
			<img src={preview} alt={name} class="cursor-pointer {sizing} {imageClass}" />
		</button>
	{:else}
		<img src={preview} alt={name} class="cursor-pointer {sizing} {imageClass}" />
	{/if}

	{#if !readonly}
		<div
			class="absolute top-1 right-1 flex items-center justify-center opacity-0 transition-opacity group-hover:opacity-100"
		>
			<RemoveButton {id} {onRemove} class="text-white" />
		</div>
	{/if}

	{#if showName && caption}
		<p
			class="pointer-events-none absolute right-0 bottom-0 left-0 truncate bg-gradient-to-t from-black/70 to-transparent px-2 pt-4 pb-1 text-[11px] text-white"
			data-testid="attachment-caption"
		>
			{caption}
		</p>
	{/if}
</div>
