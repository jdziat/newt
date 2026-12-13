import { describe, it, expect } from 'vitest';
import { quantileKey, sortedQuantileKeys, quantileLabel } from '$lib/utils/forecast-quantile';

// All 21 server-native quantile keys (from curl, %-formatted by server %.4g)
const NATIVE_21_KEYS = [
	'0.01', '0.05', '0.1', '0.15', '0.2', '0.25', '0.3', '0.35', '0.4', '0.45',
	'0.5', '0.55', '0.6', '0.65', '0.7', '0.75', '0.8', '0.85', '0.9', '0.95', '0.99'
] as const;

// Simulate a server response with ALL 21 quantiles keyed by %.4g
function make21QuantileRecord(): Record<string, (number | null)[]> {
	const rec: Record<string, (number | null)[]> = {};
	for (const k of NATIVE_21_KEYS) {
		rec[k] = [parseFloat(k) * 10]; // dummy values
	}
	return rec;
}

// Simulate float32 imprecision in quantile_levels array (as the server may emit
// slightly off float values when serializing float32 levels to JSON)
const FLOAT32_LEVELS = [
	0.009999999776482582,  // float32(0.01)
	0.05000000074505806,   // float32(0.05)
	0.10000000149011612,   // float32(0.1)
	0.15000000596046448,   // float32(0.15)
	0.20000000298023224,   // float32(0.2)
	0.25,                  // exact
	0.30000001192092896,   // float32(0.3)
	0.3499999940395355,    // float32(0.35)
	0.4000000059604645,    // float32(0.4)
	0.44999998807907104,   // float32(0.45)
	0.5,                   // exact
	0.550000011920929,     // float32(0.55)
	0.6000000238418579,    // float32(0.6)
	0.6499999761581421,    // float32(0.65)
	0.699999988079071,     // float32(0.7)
	0.75,                  // exact
	0.800000011920929,     // float32(0.8)
	0.8500000238418579,    // float32(0.85)
	0.8999999761581421,    // float32(0.9)
	0.949999988079071,     // float32(0.95)
	0.9900000095367432     // float32(0.99)
];

describe('quantileKey', () => {
	it('formats clean doubles correctly', () => {
		expect(quantileKey(0.1)).toBe('0.1');
		expect(quantileKey(0.25)).toBe('0.25');
		expect(quantileKey(0.5)).toBe('0.5');
		expect(quantileKey(0.75)).toBe('0.75');
		expect(quantileKey(0.9)).toBe('0.9');
		expect(quantileKey(0.01)).toBe('0.01');
		expect(quantileKey(0.99)).toBe('0.99');
	});

	it('handles float32 imprecision: maps to the same %.4g key as the server', () => {
		// For each imprecise float32 value, quantileKey should produce the same
		// string as the server's %.4g formatting of the clean value
		const expected = NATIVE_21_KEYS;
		for (let i = 0; i < FLOAT32_LEVELS.length; i++) {
			expect(quantileKey(FLOAT32_LEVELS[i])).toBe(expected[i]);
		}
	});

	it('all 21 native levels map to their expected keys', () => {
		const clean = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
			0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99];
		for (let i = 0; i < clean.length; i++) {
			expect(quantileKey(clean[i])).toBe(NATIVE_21_KEYS[i]);
		}
	});
});

describe('sortedQuantileKeys', () => {
	it('returns keys sorted numerically ascending', () => {
		const rec = { '0.9': [], '0.1': [], '0.5': [] };
		expect(sortedQuantileKeys(rec)).toEqual(['0.1', '0.5', '0.9']);
	});

	it('returns all 21 keys when given a full 21-key response', () => {
		const rec = make21QuantileRecord();
		const keys = sortedQuantileKeys(rec);
		expect(keys).toHaveLength(21);
		expect(keys).toEqual([...NATIVE_21_KEYS]);
	});

	it('returns empty array for empty record', () => {
		expect(sortedQuantileKeys({})).toEqual([]);
	});
});

describe('quantileLabel', () => {
	it('formats keys as p-percentages', () => {
		expect(quantileLabel('0.1')).toBe('p10');
		expect(quantileLabel('0.01')).toBe('p1');
		expect(quantileLabel('0.99')).toBe('p99');
		expect(quantileLabel('0.5')).toBe('p50');
		expect(quantileLabel('0.25')).toBe('p25');
		expect(quantileLabel('0.75')).toBe('p75');
	});
});

describe('21-column table simulation — the key-mapping fix', () => {
	it('all 21 keys look up non-null values (no -- cells)', () => {
		const record = make21QuantileRecord();
		const keys = sortedQuantileKeys(record);

		expect(keys).toHaveLength(21);

		for (const key of keys) {
			const arr = record[key];
			expect(arr).toBeDefined();
			expect(arr.length).toBeGreaterThan(0);
			// The cell value: simulates formatCell logic (null → "—", else value)
			const cellVal = arr?.[0];
			expect(cellVal).not.toBeNull();
		}
	});

	it('table columns from Object.keys match all 21 server quantile keys', () => {
		// Simulate the server returning all 21 keys
		const serverQuantiles = make21QuantileRecord();
		// ForecastResultsTable now uses sortedQuantileKeys(target.quantiles)
		const columns = sortedQuantileKeys(serverQuantiles);
		// Every column key must exist in the quantiles record
		for (const col of columns) {
			expect(serverQuantiles[col]).toBeDefined();
		}
		expect(columns).toHaveLength(21);
	});
});
