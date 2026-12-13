import { describe, it, expect } from 'vitest';
import {
	collectLabels,
	excerptAround,
	rankHits,
	searchConversations,
	searchGenerations,
	type ConversationRow
} from '$lib/services/search';
import type { StoredGeneration } from '$lib/types/api';

const conv = (over: Partial<ConversationRow> = {}): ConversationRow => ({
	id: 'c1',
	name: 'Fox poster',
	lastModified: 100,
	...over
});

const gen = (over: Partial<StoredGeneration> = {}): StoredGeneration =>
	({ id: 'g1', type: 'image', prompt: 'a red fox in deep snow', created: 100, ...over }) as StoredGeneration;

describe('searchConversations', () => {
	it('finds nothing for an empty query', () => {
		expect(searchConversations([conv()], '   ')).toEqual([]);
	});

	it('matches the name', () => {
		const [hit] = searchConversations([conv()], 'fox');
		expect(hit.matchedOn).toBe('name');
	});

	it('matches a label, and says so', () => {
		const [hit] = searchConversations([conv({ name: 'Untitled', labels: ['storyboard'] })], 'story');
		expect(hit.matchedOn).toBe('label');
		expect(hit.labels).toEqual(['storyboard']);
	});

	it('reaches inside the transcript and quotes what it found', () => {
		const rows = [conv({ name: 'Untitled', content: 'we agreed the ridge should be wind-scoured' })];
		const [hit] = searchConversations(rows, 'wind-scoured');
		expect(hit.matchedOn).toBe('content');
		expect(hit.excerpt).toContain('wind-scoured');
	});
});

describe('searchGenerations', () => {
	it('matches the prompt', () => {
		const [hit] = searchGenerations([gen()], 'deep snow');
		expect(hit.matchedOn).toBe('prompt');
		expect(hit.kind).toBe('image');
	});

	it('tells a clip from a picture', () => {
		const [hit] = searchGenerations([gen({ type: 'video' })], 'fox');
		expect(hit.kind).toBe('video');
	});

	it('ignores a row that matches nothing', () => {
		expect(searchGenerations([gen()], 'submarine')).toEqual([]);
	});
});

describe('rankHits', () => {
	it('puts a deliberate label match above a word buried in a transcript', () => {
		const hits = [
			...searchConversations([conv({ id: 'buried', name: 'x', content: 'fox' })], 'fox'),
			...searchConversations([conv({ id: 'labelled', name: 'x', labels: ['fox'] })], 'fox')
		];
		expect(rankHits(hits)[0].id).toBe('labelled');
	});

	it('breaks a tie on recency', () => {
		const hits = [
			...searchConversations([conv({ id: 'old', lastModified: 1 })], 'fox'),
			...searchConversations([conv({ id: 'new', lastModified: 9 })], 'fox')
		];
		expect(rankHits(hits)[0].id).toBe('new');
	});

	it('gives a pin a nudge, not a free pass', () => {
		const hits = [
			...searchConversations([conv({ id: 'pinned-content', content: 'fox', name: 'x', pinned: true })], 'fox'),
			...searchConversations([conv({ id: 'unpinned-name', name: 'fox' })], 'fox')
		];
		expect(rankHits(hits)[0].id).toBe('unpinned-name');
	});
});

describe('excerptAround', () => {
	it('keeps the match inside the window', () => {
		const text = 'x'.repeat(400) + 'NEEDLE' + 'y'.repeat(400);
		expect(excerptAround(text, 'needle')).toContain('NEEDLE');
	});

	it('does not ellipsise a short string', () => {
		expect(excerptAround('a red fox', 'fox')).toBe('a red fox');
	});
});

describe('collectLabels', () => {
	it('counts across both kinds, commonest first', () => {
		const out = collectLabels(
			[conv({ labels: ['poster', 'fox'] }), conv({ id: 'c2', labels: ['poster'] })],
			[gen({ labels: ['poster'] })]
		);
		expect(out[0]).toEqual({ label: 'poster', count: 3 });
		expect(out.map((l) => l.label)).toContain('fox');
	});
});
