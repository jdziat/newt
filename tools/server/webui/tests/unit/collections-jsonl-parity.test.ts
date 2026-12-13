/**
 * Parity table: client-side validateDatasetJsonl must accept/reject exactly
 * what the server (Task 3) accepts/rejects. Each fixture is a complete
 * test case derived from the documented server rules.
 */
import { describe, it, expect } from 'vitest';
import { validateDatasetJsonl } from '$lib/utils/collections-jsonl';

function line(obj: object): string {
	return JSON.stringify(obj);
}

interface ParityCase {
	name: string;
	text: string;
	accept: boolean;
	/** Substring that must appear in errors when accept=false */
	errorContains?: string;
}

const PARITY_CASES: ParityCase[] = [
	// ── Valid cases ───────────────────────────────────────────────────────────

	{
		name: 'minimal valid series (id + values)',
		text: line({ id: 't0', values: [1.0, 2.5, 3.1] }),
		accept: true
	},
	{
		name: 'null values in target series are accepted',
		text: line({ id: 't0', values: [1.0, null, 3.1, null] }),
		accept: true
	},
	{
		name: 'null values in covariate are accepted',
		text: line({
			id: 't0',
			values: [1.0, 2.0],
			covariates: [{ role: 'past_covariate', values: [null, 0.5] }]
		}),
		accept: true
	},
	{
		name: 'covariate with role past_covariate',
		text: line({
			id: 't0',
			values: [1, 2, 3],
			covariates: [{ role: 'past_covariate', values: [0, 1, 2] }]
		}),
		accept: true
	},
	{
		name: 'covariate with role future_covariate',
		text: line({
			id: 't0',
			values: [1, 2, 3],
			covariates: [{ role: 'future_covariate', values: [0, 1, 2] }]
		}),
		accept: true
	},
	{
		name: 'covariate with role past (alias)',
		text: line({ id: 't0', values: [1, 2], covariates: [{ role: 'past' }] }),
		accept: true
	},
	{
		name: 'covariate with role future (alias)',
		text: line({ id: 't0', values: [1, 2], covariates: [{ role: 'future' }] }),
		accept: true
	},
	{
		name: 'covariate with role known_covariate',
		text: line({ id: 't0', values: [1, 2], covariates: [{ role: 'known_covariate' }] }),
		accept: true
	},
	{
		name: 'multiple series with unique ids',
		text: [
			line({ id: 'a', values: [1, 2] }),
			line({ id: 'b', values: [3, 4] }),
			line({ id: 'c', values: [5, 6] })
		].join('\n'),
		accept: true
	},
	{
		name: 'empty file is valid (zero series)',
		text: '',
		accept: true
	},

	// ── Rejected cases ────────────────────────────────────────────────────────

	{
		name: 'missing id field',
		text: line({ values: [1, 2, 3] }),
		accept: false,
		errorContains: 'id'
	},
	{
		name: 'empty string id',
		text: line({ id: '', values: [1, 2, 3] }),
		accept: false,
		errorContains: 'id'
	},
	{
		name: 'duplicate ids within file',
		text: [line({ id: 'dup', values: [1, 2] }), line({ id: 'dup', values: [3, 4] })].join('\n'),
		accept: false,
		errorContains: 'dup'
	},
	{
		name: 'top-level role key rejected (series level, not covariate)',
		text: line({ id: 't0', role: 'past_covariate', values: [1, 2, 3] }),
		accept: false,
		errorContains: 'role'
	},
	{
		name: 'top-level role: target also rejected',
		text: line({ id: 't0', role: 'target', values: [1, 2, 3] }),
		accept: false,
		errorContains: 'role'
	},
	{
		name: 'covariate role "target" rejected',
		text: line({
			id: 't0',
			values: [1, 2, 3],
			covariates: [{ role: 'target', values: [0, 0, 0] }]
		}),
		accept: false,
		errorContains: "cannot be 'target'"
	},
	{
		name: 'missing values field',
		text: line({ id: 't0' }),
		accept: false,
		errorContains: 'values'
	},
	{
		name: 'values is not an array',
		text: line({ id: 't0', values: 42 }),
		accept: false,
		errorContains: 'values'
	},
	{
		name: 'non-numeric non-null in values array',
		text: line({ id: 't0', values: [1, 'not-a-number', 3] }),
		accept: false,
		errorContains: 'values'
	}
];

describe('validateDatasetJsonl — server parity table', () => {
	for (const { name, text, accept, errorContains } of PARITY_CASES) {
		it(name, () => {
			const result = validateDatasetJsonl(text);

			if (accept) {
				expect(result.ok, `Expected OK but got errors: ${result.errors.join('; ')}`).toBe(true);
				expect(result.errors).toHaveLength(0);
			} else {
				expect(result.ok, `Expected rejection but got OK`).toBe(false);
				expect(result.errors.length).toBeGreaterThan(0);
				if (errorContains) {
					const found = result.errors.some((e) => e.includes(errorContains));
					expect(
						found,
						`Expected an error containing "${errorContains}" but got: ${result.errors.join('; ')}`
					).toBe(true);
				}
			}
		});
	}
});
