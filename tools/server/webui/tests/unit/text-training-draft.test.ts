import { describe, expect, it } from 'vitest';
import {
	emptyTextTrainingDraft,
	readTextTrainingDraft,
	sanitizeTextTrainingDraft,
	writeTextTrainingDraft
} from '../../src/lib/services/text-training-draft';

describe('text training draft storage', () => {
	it('round-trips both sources, method and explicit optional zero parameters without job metadata', () => {
		let stored = '';
		const draft = {
			...emptyTextTrainingDraft(),
			dataMode: 'text' as const,
			dataPath: '/server/a.txt',
			dataText: 'exact\ntext\n',
			useLora: false,
			showAdvanced: true,
			optimizer: 'sgd' as const,
			repeatedParams: {
				chunk_tokens: 0,
				packing: false,
				save_path: '',
				data_text: 'must not duplicate',
				model: 'must not duplicate'
			}
		};
		expect(
			writeTextTrainingDraft(
				{
					setItem: (_key, value) => {
						stored = value;
					}
				},
				draft
			)
		).toBe(true);
		const restored = readTextTrainingDraft({ getItem: () => stored })!;
		expect(restored).toMatchObject({
			dataMode: 'text',
			dataPath: '/server/a.txt',
			dataText: 'exact\ntext\n',
			useLora: false,
			showAdvanced: true,
			optimizer: 'sgd'
		});
		expect(restored.repeatedParams).toEqual({ chunk_tokens: 0, packing: false, save_path: '' });
	});
	it('ignores corrupt, unknown-version, nonfinite and unrecognized fields', () => {
		for (const input of ['broken', '{"version":2,"draft":{}}', 'null'])
			expect(readTextTrainingDraft({ getItem: () => input })).toBeNull();
		const draft = sanitizeTextTrainingDraft({
			epochs: NaN,
			learningRate: Infinity,
			dataMode: 'upload',
			optimizer: 'bad',
			flashAttnValue: 'yes',
			files: ['fake.bin'],
			job: { status: 'completed' }
		})!;
		expect(draft).toEqual(emptyTextTrainingDraft());
		expect(draft).not.toHaveProperty('files');
	});
	it('reports unavailable or full storage without throwing', () => {
		expect(
			readTextTrainingDraft({
				getItem: () => {
					throw new Error('blocked');
				}
			})
		).toBeNull();
		expect(
			writeTextTrainingDraft(
				{
					setItem: () => {
						throw new Error('quota');
					}
				},
				emptyTextTrainingDraft()
			)
		).toBe(false);
	});
});
