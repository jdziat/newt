import { describe, it, expect } from 'vitest';

/**
 * A PIN IS PROTECTION FROM A SWEEP, NOT A LOCK.
 *
 * "Delete all chats" and "Clear images" were both one click from unrecoverable.
 * These fix the rule the two bulk paths and the age-based prune all share:
 * a pinned row is not part of "all".
 */
function sweep<T extends { id: string; pinned?: boolean }>(rows: T[]) {
	const doomed = rows.filter((r) => !r.pinned).map((r) => r.id);
	return { deleted: doomed, kept: rows.length - doomed.length };
}

function prune<T extends { id: string; pinned?: boolean }>(all: T[], limit: number) {
	if (all.length <= limit) return [];
	return all
		.slice(limit)
		.filter((g) => !g.pinned)
		.map((g) => g.id);
}

const row = (id: string, pinned = false) => ({ id, pinned });

describe('bulk delete', () => {
	it('takes the unpinned and reports what it kept', () => {
		const r = sweep([row('a'), row('b', true), row('c')]);
		expect(r.deleted).toEqual(['a', 'c']);
		expect(r.kept).toBe(1);
	});

	it('deletes nothing when everything is pinned', () => {
		const r = sweep([row('a', true), row('b', true)]);
		expect(r.deleted).toEqual([]);
		expect(r.kept).toBe(2);
	});

	it('is unchanged for rows written before pinning existed', () => {
		const legacy = [{ id: 'a' }, { id: 'b' }];
		expect(sweep(legacy).deleted).toEqual(['a', 'b']);
	});
});

describe('the age-based prune', () => {
	it('never evicts a pinned row that fell past the cap', () => {
		const all = [row('new1'), row('new2'), row('old-pinned', true), row('old')];
		expect(prune(all, 2)).toEqual(['old']);
	});

	it('leaves everything alone under the cap', () => {
		expect(prune([row('a'), row('b')], 5)).toEqual([]);
	});
});
