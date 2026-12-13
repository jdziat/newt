import { describe, expect, it } from 'vitest';
import {
	MAX_REFERENCES,
	resolveReferenceArtifacts,
	type RenderedArtifact
} from '../../src/lib/services/video-keyframes';

const art = (label: string, tag: string): RenderedArtifact => ({
	label,
	dataUrl: `data:image/png;base64,${tag}`
});

const SHOTS = [art('wide', 'AAA'), art('close', 'BBB'), art('dusk', 'CCC')];

describe('resolveReferenceArtifacts', () => {
	it('matches subjects by label and strips the data URL prefix', () => {
		const { references, warnings } = resolveReferenceArtifacts(['wide', 'dusk'], SHOTS);
		expect(references).toEqual(['AAA', 'CCC']);
		expect(warnings).toEqual([]);
	});

	it('matches by 1-based position, which is how the model was shown them', () => {
		const { references } = resolveReferenceArtifacts(['1', '3'], SHOTS);
		expect(references).toEqual(['AAA', 'CCC']);
	});

	it('uses a repeated subject once and says so', () => {
		const { references, warnings } = resolveReferenceArtifacts(['wide', 'wide'], SHOTS);
		expect(references).toEqual(['AAA']);
		expect(warnings.join(' ')).toContain('twice');
	});

	it('explains what it dropped instead of failing the render', () => {
		const { references, warnings } = resolveReferenceArtifacts(['wide', 'nonesuch'], SHOTS);
		expect(references).toEqual(['AAA']);
		expect(warnings.join(' ')).toContain('nonesuch');
	});

	it('warns when there is nothing to resolve against', () => {
		const { references, warnings } = resolveReferenceArtifacts(['wide'], []);
		expect(references).toEqual([]);
		expect(warnings.join(' ')).toContain('no pictures had been rendered');
	});

	it('stops at the adapter trained ceiling', () => {
		// One more than the ceiling, whatever the ceiling is: the test must not
		// re-state the number, or raising it silently stops exercising the cap.
		const many = Array.from({ length: MAX_REFERENCES + 1 }, (_, i) => art(`a${i}`, String(i + 1)));
		const { references, warnings } = resolveReferenceArtifacts(
			many.map((m) => m.label as string),
			many
		);
		expect(references).toHaveLength(MAX_REFERENCES);
		expect(warnings.join(' ')).toContain(String(MAX_REFERENCES));
	});

	it('returns nothing when the model named none', () => {
		expect(resolveReferenceArtifacts([], SHOTS)).toEqual({ references: [], warnings: [] });
	});
});

describe('the generate_video tool call', () => {
	it('reads a subject list off the tool call, dropping blanks and non-strings', async () => {
		const { parseVideoToolCall } = await import('../../src/lib/services/video-tool');
		const serialized = JSON.stringify([
			{
				id: 'v1',
				type: 'function',
				function: {
					name: 'generate_video',
					arguments: JSON.stringify({
						prompt: 'the fox walks along the ridge',
						references: ['wide', '', 7, 'wide', 'dusk']
					})
				}
			}
		]);
		const call = parseVideoToolCall(serialized);
		expect(call?.references).toEqual(['wide', 'wide', 'dusk']);
	});

	it('leaves references off when the model named none', async () => {
		const { parseVideoToolCall } = await import('../../src/lib/services/video-tool');
		const serialized = JSON.stringify([
			{
				id: 'v1',
				type: 'function',
				function: {
					name: 'generate_video',
					arguments: JSON.stringify({ prompt: 'a clip' })
				}
			}
		]);
		expect(parseVideoToolCall(serialized)?.references).toBeUndefined();
	});
});
