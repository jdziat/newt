<script lang="ts">
	import { onMount } from 'svelte';
	import { Search, MessageSquare, Image as ImageIcon, Film, Pin, Tag } from '@lucide/svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import { Badge } from '$lib/components/ui/badge';
	import { Button } from '$lib/components/ui/button';
	import { DatabaseService } from '$lib/services/database';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import {
		collectLabels,
		rankHits,
		searchConversations,
		searchGenerations,
		type ConversationRow,
		type SearchHit
	} from '$lib/services/search';

	/**
	 * ONE PLACE TO FIND ANYTHING THIS BROWSER HOLDS.
	 *
	 * The chat sidebar could filter conversations by name, which finds a chat
	 * only if it was renamed. The words inside a conversation, the prompt a
	 * picture came from and the labels on either were unreachable.
	 */
	let query = $state('');
	let rows = $state<ConversationRow[]>([]);
	let loading = $state(true);

	// TRANSCRIPTS ARE LOADED ONCE, NOT PER KEYSTROKE. Reading every message of
	// every conversation out of Dexie on each character typed would make the
	// field unusable on a real history.
	onMount(async () => {
		try {
			const convs = await DatabaseService.getAllConversations();
			const withText: ConversationRow[] = [];
			for (const c of convs) {
				const messages = await DatabaseService.getConversationMessages(c.id);
				withText.push({
					id: c.id,
					name: c.name,
					lastModified: c.lastModified,
					labels: c.labels,
					pinned: c.pinned,
					content: messages.map((m) => m.content ?? '').join('\n')
				});
			}
			rows = withText;
		} finally {
			loading = false;
		}
	});

	let generations = $derived(activityStore.recentGenerations);
	let hits = $derived(
		rankHits([...searchConversations(rows, query), ...searchGenerations(generations, query)])
	);
	let labels = $derived(collectLabels(rows, generations));

	const ICON = { conversation: MessageSquare, image: ImageIcon, video: Film } as const;
	const WHY: Record<SearchHit['matchedOn'], string> = {
		label: 'label',
		name: 'name',
		prompt: 'prompt',
		content: 'in the transcript'
	};

	function open(hit: SearchHit) {
		window.location.hash = hit.kind === 'conversation' ? `/chat/${hit.id}` : '/gallery';
	}
</script>

<div class="flex h-full min-h-0 flex-col">
	<header class="border-b p-4">
		<div class="relative mx-auto max-w-3xl">
			<Search
				class="pointer-events-none absolute left-3 top-1/2 z-10 h-4 w-4 -translate-y-1/2 text-muted-foreground"
			/>
			<!-- svelte-ignore a11y_autofocus -->
			<Input
				bind:value={query}
				autofocus
				placeholder="Search chats, prompts and labels"
				aria-label="Search everything"
				data-testid="search-input"
				class="h-11 pl-9 text-base"
			/>
		</div>

		{#if labels.length > 0}
			<div class="mx-auto mt-3 flex max-w-3xl flex-wrap gap-1.5" data-testid="search-labels">
				{#each labels.slice(0, 12) as { label, count } (label)}
					<Button
						variant="outline"
						size="sm"
						class="h-6 gap-1 px-2 text-xs"
						onclick={() => (query = label)}
					>
						<Tag class="h-3 w-3" />
						{label}
						<span class="text-muted-foreground">{count}</span>
					</Button>
				{/each}
			</div>
		{/if}
	</header>

	<div class="min-h-0 flex-1 overflow-y-auto p-4">
		<div class="mx-auto max-w-3xl space-y-2">
			{#if loading}
				<p class="py-12 text-center text-sm text-muted-foreground">Reading your history…</p>
			{:else if !query.trim()}
				<p class="py-12 text-center text-sm text-muted-foreground" data-testid="search-idle">
					{rows.length}
					{rows.length === 1 ? 'conversation' : 'conversations'} and {generations.length}
					{generations.length === 1 ? 'render' : 'renders'} to search. Type a word, or pick a label.
				</p>
			{:else if hits.length === 0}
				<p class="py-12 text-center text-sm text-muted-foreground" data-testid="search-empty">
					Nothing matches "{query.trim()}".
				</p>
			{:else}
				<p class="pb-1 text-xs text-muted-foreground" data-testid="search-count">
					{hits.length}
					{hits.length === 1 ? 'result' : 'results'}
				</p>
				{#each hits as hit (hit.kind + hit.id)}
					{@const Icon = ICON[hit.kind]}
					<button
						type="button"
						class="flex w-full items-start gap-3 rounded-lg border border-border/60 p-3 text-left transition-colors hover:bg-accent"
						data-testid="search-hit"
						onclick={() => open(hit)}
					>
						<Icon class="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" />
						<span class="min-w-0 flex-1">
							<span class="flex items-center gap-1.5">
								{#if hit.pinned}
									<Pin class="h-3 w-3 shrink-0 text-muted-foreground" />
								{/if}
								<span class="truncate text-sm font-medium">{hit.title}</span>
							</span>
							{#if hit.excerpt}
								<span class="mt-0.5 block line-clamp-2 text-xs text-muted-foreground">
									{hit.excerpt}
								</span>
							{/if}
							<span class="mt-1 flex flex-wrap items-center gap-1">
								<span class="text-[10px] text-muted-foreground/70">matched {WHY[hit.matchedOn]}</span>
								{#each hit.labels ?? [] as label (label)}
									<Badge variant="secondary" class="h-4 px-1 text-[9px] font-normal">{label}</Badge>
								{/each}
							</span>
						</span>
					</button>
				{/each}
			{/if}
		</div>
	</div>
</div>
