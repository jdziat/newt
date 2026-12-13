import type { StoredGeneration } from '$lib/types/api';

/**
 * ONE SEARCH OVER EVERYTHING THE BROWSER HOLDS.
 *
 * The chat sidebar could already filter conversations by NAME, which finds a
 * chat only if the user remembered to rename it. Everything else this app
 * stores was unsearchable: the words inside a conversation, the prompt a
 * picture was rendered from, and the labels the user attached to either.
 *
 * Pure, and free of Dexie and Svelte, so the ranking rules can be tested
 * without a browser. The caller supplies the rows.
 */

export type SearchKind = 'conversation' | 'image' | 'video';

export interface SearchHit {
	kind: SearchKind;
	id: string;
	/** What to show as the row's heading. */
	title: string;
	/** The matching text, trimmed around the match. */
	excerpt?: string;
	/** Which field matched, so the UI can say why this row is here. */
	matchedOn: 'name' | 'label' | 'prompt' | 'content';
	labels?: string[];
	pinned?: boolean;
	/** Higher sorts first. */
	score: number;
	timestamp: number;
}

export interface ConversationRow {
	id: string;
	name: string;
	lastModified: number;
	labels?: string[];
	pinned?: boolean;
	/** Every message's text, joined. Supplied by the caller. */
	content?: string;
}

/** A label match is exact-ish: the user chose the word, so a substring of it is a match. */
function matchesLabel(labels: string[] | undefined, q: string): string | null {
	for (const l of labels ?? []) {
		if (l.toLowerCase().includes(q)) return l;
	}
	return null;
}

/** The match with enough either side to read, without dumping a whole message. */
export function excerptAround(text: string, q: string, width = 90): string {
	const i = text.toLowerCase().indexOf(q);
	if (i < 0) return text.slice(0, width);
	const start = Math.max(0, i - Math.floor(width / 3));
	const end = Math.min(text.length, i + q.length + Math.floor((width * 2) / 3));
	return `${start > 0 ? '…' : ''}${text.slice(start, end).trim()}${end < text.length ? '…' : ''}`;
}

/**
 * Scores are ordered by how deliberate the match is: a label the user typed
 * beats a title, which beats a prompt, which beats a word buried in a
 * transcript. A pinned row gets a nudge, never a free pass: a pin says "keep
 * this", not "this answers every query".
 */
const SCORE = { label: 100, name: 80, prompt: 60, content: 40, pinnedBonus: 5 } as const;

export function searchConversations(rows: ConversationRow[], query: string): SearchHit[] {
	const q = query.trim().toLowerCase();
	if (!q) return [];

	const hits: SearchHit[] = [];
	for (const row of rows) {
		const label = matchesLabel(row.labels, q);
		const inName = row.name.toLowerCase().includes(q);
		const inContent = row.content ? row.content.toLowerCase().includes(q) : false;
		if (!label && !inName && !inContent) continue;

		const matchedOn: SearchHit['matchedOn'] = label ? 'label' : inName ? 'name' : 'content';
		const base = label ? SCORE.label : inName ? SCORE.name : SCORE.content;
		hits.push({
			kind: 'conversation',
			id: row.id,
			title: row.name || 'Untitled conversation',
			excerpt: matchedOn === 'content' && row.content ? excerptAround(row.content, q) : undefined,
			matchedOn,
			labels: row.labels,
			pinned: row.pinned,
			score: base + (row.pinned ? SCORE.pinnedBonus : 0),
			timestamp: row.lastModified
		});
	}
	return hits;
}

export function searchGenerations(rows: StoredGeneration[], query: string): SearchHit[] {
	const q = query.trim().toLowerCase();
	if (!q) return [];

	const hits: SearchHit[] = [];
	for (const row of rows) {
		const label = matchesLabel(row.labels, q);
		const prompt = row.prompt ?? '';
		const inPrompt = prompt.toLowerCase().includes(q);
		if (!label && !inPrompt) continue;

		hits.push({
			kind: row.type === 'video' ? 'video' : 'image',
			id: row.id,
			title: prompt || `(no prompt) ${row.id}`,
			excerpt: inPrompt ? excerptAround(prompt, q) : undefined,
			matchedOn: label ? 'label' : 'prompt',
			labels: row.labels,
			pinned: row.pinned,
			score: (label ? SCORE.label : SCORE.prompt) + (row.pinned ? SCORE.pinnedBonus : 0),
			timestamp: row.created ?? 0
		});
	}
	return hits;
}

/** Best match first; ties broken by recency, so a fresh row wins a stale one. */
export function rankHits(hits: SearchHit[]): SearchHit[] {
	return [...hits].sort((a, b) => b.score - a.score || b.timestamp - a.timestamp);
}

/** Every label in use, with how many rows carry it, commonest first. */
export function collectLabels(
	conversations: ConversationRow[],
	generations: StoredGeneration[]
): Array<{ label: string; count: number }> {
	const counts = new Map<string, number>();
	for (const row of [...conversations, ...generations]) {
		for (const l of row.labels ?? []) counts.set(l, (counts.get(l) ?? 0) + 1);
	}
	return [...counts.entries()]
		.map(([label, count]) => ({ label, count }))
		.sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}
