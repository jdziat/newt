import { describe, it, expect } from 'vitest';
import { midTruncateModel } from '$lib/utils/model-name';

describe('midTruncateModel', () => {
	it('leaves a short name alone', () => {
		expect(midTruncateModel('Qwen3-30B-A3B')).toBe('Qwen3-30B-A3B');
	});

	it('keeps the quant suffix, which is the part builds differ in', () => {
		const a = midTruncateModel('Gemma-4-E4B-Instruct-Community-Experimental-Q8_K_P');
		const b = midTruncateModel('Gemma-4-E4B-Instruct-Community-Experimental-UD-Q4_K_XL');
		expect(a).toContain('Q8_K_P');
		expect(b).toContain('Q4_K_XL');
		expect(a).not.toBe(b);
	});

	it('keeps the family prefix too', () => {
		expect(midTruncateModel('Qwen3.8-27B-Instruct-Community-Experimental-Q8_K_P')).toMatch(
			/^Qwen3\.8-27B/
		);
	});

	it('never exceeds the limit', () => {
		const long = 'A'.repeat(200);
		expect(midTruncateModel(long, 34).length).toBeLessThanOrEqual(34);
	});

	it('survives an empty name', () => {
		expect(midTruncateModel('')).toBe('');
	});
});
