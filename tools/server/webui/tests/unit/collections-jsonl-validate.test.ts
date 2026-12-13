import { describe, it, expect } from 'vitest';
import { validateDatasetJsonl } from '$lib/utils/collections-jsonl';

// ── Helper ───────────────────────────────────────────────────────────────────

/** Build a JSONL string from an array of objects. */
function toJsonl(rows: object[]): string {
	return rows.map((r) => JSON.stringify(r)).join('\n');
}

// ── Valid inputs ─────────────────────────────────────────────────────────────

describe('validateDatasetJsonl — valid inputs', () => {
	it('accepts a single valid series with id', () => {
		const text = toJsonl([{ id: 't0', values: [1, 2, 3, 4, 5] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(true);
		expect(r.errors).toHaveLength(0);
		expect(r.nSeries).toBe(1);
		expect(r.nTargets).toBe(5);
	});

	it('accepts multiple valid series with unique ids and sums nSeries / nTargets', () => {
		const text = toJsonl([
			{ id: 'a', values: [1, 2, 3] },
			{ id: 'b', values: [4, 5, 6, 7] },
			{ id: 'c', values: [8, 9] }
		]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(true);
		expect(r.nSeries).toBe(3);
		expect(r.nTargets).toBe(9); // 3 + 4 + 2
	});

	it('accepts null values in series (missing data)', () => {
		const text = toJsonl([{ id: 's1', values: [1, null, 3, null] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(true);
		expect(r.nTargets).toBe(4);
	});

	it('ignores empty / blank lines', () => {
		const text = [
			'',
			JSON.stringify({ id: 'p', values: [1, 2] }),
			'   ',
			JSON.stringify({ id: 'q', values: [3] })
		].join('\n');
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(true);
		expect(r.nSeries).toBe(2);
		expect(r.nTargets).toBe(3);
	});

	it('accepts a series with valid past_covariate', () => {
		const text = toJsonl([
			{
				id: 's1',
				values: [1, 2, 3],
				covariates: [{ role: 'past_covariate', values: [0.1, 0.2, 0.3] }]
			}
		]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(true);
	});

	it('accepts all valid covariate roles', () => {
		const roles = ['past_covariate', 'future_covariate', 'past', 'future', 'known_covariate'];
		const text = toJsonl([
			{
				id: 's1',
				values: [1, 2, 3],
				covariates: roles.map((role) => ({ role, values: [0, 1, 2] }))
			}
		]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(true);
	});

	it('accepts covariates without a values array', () => {
		const text = toJsonl([{ id: 's1', values: [1, 2], covariates: [{ role: 'past' }] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(true);
	});

	it('returns nSeries=0 and nTargets=0 for empty input', () => {
		const r = validateDatasetJsonl('');
		expect(r.ok).toBe(true);
		expect(r.nSeries).toBe(0);
		expect(r.nTargets).toBe(0);
	});

	it('returns nSeries=0 and nTargets=0 for whitespace-only input', () => {
		const r = validateDatasetJsonl('   \n  \n  ');
		expect(r.ok).toBe(true);
		expect(r.nSeries).toBe(0);
		expect(r.nTargets).toBe(0);
	});
});

// ── id validation ─────────────────────────────────────────────────────────────

describe('validateDatasetJsonl — id errors', () => {
	it('errors when "id" is missing', () => {
		const text = toJsonl([{ values: [1, 2, 3] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.toLowerCase().includes('id'))).toBe(true);
	});

	it('errors when "id" is an empty string', () => {
		const text = toJsonl([{ id: '', values: [1, 2, 3] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.toLowerCase().includes('id'))).toBe(true);
	});

	it('errors when "id" is not a string', () => {
		const text = toJsonl([{ id: 42, values: [1, 2, 3] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.toLowerCase().includes('id'))).toBe(true);
	});

	it('errors on duplicate ids, naming both line numbers', () => {
		const text = toJsonl([
			{ id: 'dup', values: [1, 2] },
			{ id: 'unique', values: [3, 4] },
			{ id: 'dup', values: [5, 6] }
		]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		// Error should mention the duplicate id
		expect(r.errors.some((e) => e.includes('dup'))).toBe(true);
		// First line should be counted, dup line should not
		expect(r.nSeries).toBe(2); // line 1 + line 2, not line 3
	});
});

// ── top-level role rejected ───────────────────────────────────────────────────

describe('validateDatasetJsonl — top-level role rejected', () => {
	it('errors when the line has a top-level "role" key', () => {
		const text = toJsonl([{ id: 's1', role: 'past_covariate', values: [1, 2, 3] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.includes('role'))).toBe(true);
	});

	it('rejects top-level role even when it is "target"', () => {
		const text = toJsonl([{ id: 's1', role: 'target', values: [1, 2, 3] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.includes('role'))).toBe(true);
	});
});

// ── Missing / invalid values ─────────────────────────────────────────────────

describe('validateDatasetJsonl — values errors', () => {
	it('errors when "values" is missing', () => {
		const text = toJsonl([{ id: 'series-1' }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.includes('values'))).toBe(true);
	});

	it('errors when "values" is not an array', () => {
		const text = toJsonl([{ id: 's1', values: 42 }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.includes('values'))).toBe(true);
	});

	it('errors on a non-numeric non-null value', () => {
		const text = toJsonl([{ id: 's1', values: [1, 'bad', 3] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.includes('values'))).toBe(true);
	});

	it('errors on invalid JSON line', () => {
		const text = 'not valid json';
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.toLowerCase().includes('json'))).toBe(true);
	});

	it('errors when a line is a JSON array instead of object', () => {
		const text = JSON.stringify([1, 2, 3]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
	});

	it('reports errors for multiple bad lines independently', () => {
		// Line 1: has id but no values → error
		// Line 2: valid
		// Line 3: has id but values is string → error
		const text = toJsonl([{ id: 'no-values' }, { id: 'ok', values: [1] }, { id: 'bad-v', values: 'string' }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		// At least 2 error lines (line 1 + line 3)
		expect(r.errors.length).toBeGreaterThanOrEqual(2);
	});
});

// ── Covariate role errors ────────────────────────────────────────────────────

describe('validateDatasetJsonl — covariate role errors', () => {
	it('errors when a covariate role is "target"', () => {
		const text = toJsonl([
			{
				id: 's1',
				values: [1, 2, 3],
				covariates: [{ role: 'target', values: [0, 0, 0] }]
			}
		]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.includes("cannot be 'target'"))).toBe(true);
	});

	it('errors when a covariate has an unknown role', () => {
		const text = toJsonl([
			{
				id: 's1',
				values: [1, 2, 3],
				covariates: [{ role: 'unknown_role' }]
			}
		]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.includes('unknown_role'))).toBe(true);
	});

	it('errors when a covariate has no role field', () => {
		const text = toJsonl([{ id: 's1', values: [1, 2], covariates: [{ values: [0, 0] }] }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.toLowerCase().includes('role'))).toBe(true);
	});

	it('errors when covariates is not an array', () => {
		const text = toJsonl([{ id: 's1', values: [1, 2], covariates: { role: 'past' } }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		expect(r.errors.some((e) => e.includes('covariates'))).toBe(true);
	});

	it('errors when covariate values contains a non-numeric non-null', () => {
		const text = toJsonl([
			{
				id: 's1',
				values: [1, 2],
				covariates: [{ role: 'past_covariate', values: ['bad'] }]
			}
		]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
	});

	it('valid line is still counted even when a later line has errors', () => {
		const text = toJsonl([{ id: 'ok', values: [1, 2] }, { id: 'no-values' }]);
		const r = validateDatasetJsonl(text);
		expect(r.ok).toBe(false);
		// The first line should be counted
		expect(r.nSeries).toBe(1);
		expect(r.nTargets).toBe(2);
	});
});
