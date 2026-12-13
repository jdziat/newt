import { describe, expect, it } from 'vitest';
import {
	MAX_KEYFRAMES,
	resolveKeyframes,
	type RenderedArtifact
} from '../../src/lib/services/video-keyframes';

const art = (label: string, tag: string): RenderedArtifact => ({
	label,
	dataUrl: `data:image/png;base64,${tag}`
});

const SHOTS = [art('wide', 'AAA'), art('close', 'BBB'), art('dusk', 'CCC')];
// 1441 frames at 24fps is the 60 second clip the chat tool asks for.
const CLIP = { frames: 1441, fps: 24 };

describe('resolveKeyframes', () => {
	it('matches by label and strips the data URL prefix', () => {
		const { keyframes } = resolveKeyframes([{ image: 'wide', at_seconds: 0 }], SHOTS, CLIP);
		expect(keyframes).toEqual([{ image: 'AAA', frame: 0 }]);
	});

	it('matches by 1-based position, which is how the model was shown them', () => {
		const { keyframes } = resolveKeyframes(
			[
				{ image: '1', at_seconds: 0 },
				{ image: '3', at_seconds: 30 }
			],
			SHOTS,
			CLIP
		);
		expect(keyframes.map((k) => k.image)).toEqual(['AAA', 'CCC']);
	});

	it('spreads keyframes the model gave no times for', () => {
		const { keyframes } = resolveKeyframes(
			[{ image: 'wide' }, { image: 'close' }, { image: 'dusk' }],
			SHOTS,
			CLIP
		);
		expect(keyframes).toHaveLength(3);
		expect(keyframes[0].frame).toBe(0);
		// Not all stacked at zero, which the server refuses.
		expect(new Set(keyframes.map((k) => k.frame)).size).toBe(3);
		expect(keyframes[2].frame).toBeLessThan(CLIP.frames);
	});

	it('always starts at frame 0', () => {
		const { keyframes } = resolveKeyframes([{ image: 'close', at_seconds: 40 }], SHOTS, CLIP);
		expect(keyframes[0].frame).toBe(0);
	});

	it('puts them in time order and never two on one slot', () => {
		const { keyframes } = resolveKeyframes(
			[
				{ image: 'dusk', at_seconds: 50 },
				{ image: 'wide', at_seconds: 0 },
				{ image: 'close', at_seconds: 0.1 }
			],
			SHOTS,
			CLIP
		);
		const frames = keyframes.map((k) => k.frame as number);
		expect(frames).toEqual([...frames].sort((a, b) => a - b));
		expect(new Set(frames).size).toBe(frames.length);
	});

	it('lands every frame on the 8-frame grid', () => {
		const { keyframes } = resolveKeyframes(
			[
				{ image: 'wide', at_seconds: 0 },
				{ image: 'close', at_seconds: 13.7 }
			],
			SHOTS,
			CLIP
		);
		for (const k of keyframes) expect((k.frame as number) % 8).toBe(0);
	});

	it('explains what it dropped instead of failing the render', () => {
		const { keyframes, warnings } = resolveKeyframes(
			[{ image: 'wide' }, { image: 'nonesuch' }],
			SHOTS,
			CLIP
		);
		expect(keyframes).toHaveLength(1);
		expect(warnings.join(' ')).toContain('nonesuch');
	});

	it('uses a repeated picture once and says so', () => {
		const { keyframes, warnings } = resolveKeyframes(
			[{ image: 'wide' }, { image: 'wide' }],
			SHOTS,
			CLIP
		);
		expect(keyframes).toHaveLength(1);
		expect(warnings.join(' ')).toContain('twice');
	});

	it('stops at the server ceiling', () => {
		// One more than the ceiling, whatever the ceiling is: the test must not
		// re-state the number, or raising it silently stops exercising the cap.
		const many = Array.from({ length: MAX_KEYFRAMES + 1 }, (_, i) => art(`a${i}`, String(i + 1)));
		const { keyframes, warnings } = resolveKeyframes(
			many.map((m) => ({ image: m.label as string })),
			many,
			CLIP
		);
		expect(keyframes).toHaveLength(MAX_KEYFRAMES);
		expect(warnings.join(' ')).toContain(String(MAX_KEYFRAMES));
	});

	it('returns nothing when there is nothing to reference', () => {
		expect(resolveKeyframes([{ image: 'wide' }], [], CLIP).keyframes).toEqual([]);
		expect(resolveKeyframes([], SHOTS, CLIP).keyframes).toEqual([]);
	});
});

describe('the tool call the model writes', () => {
	it('reads a references list off generate_video', async () => {
		const { parseVideoToolCall } = await import('../../src/lib/services/video-tool');
		const serialized = JSON.stringify([
			{
				id: 'v1',
				type: 'function',
				function: {
					name: 'generate_video',
					arguments: JSON.stringify({
						prompt: 'a walk along the ridge',
						references: ['wide', '', 7, 'dusk']
					})
				}
			}
		]);
		const call = parseVideoToolCall(serialized);
		expect(call?.references).toEqual(['wide', 'dusk']);
	});

	it('reads a keyframes list off generate_video', async () => {
		const { parseVideoToolCall } = await import('../../src/lib/services/video-tool');
		const serialized = JSON.stringify([
			{
				id: 'v1',
				type: 'function',
				function: {
					name: 'generate_video',
					arguments: JSON.stringify({
						prompt: 'a walk along the ridge',
						seconds: 10,
						keyframes: [
							{ image: 'wide', at_seconds: 0 },
							{ image: 'dusk', at_seconds: 9 },
							{ image: '' },
							'nonsense'
						]
					})
				}
			}
		]);
		const call = parseVideoToolCall(serialized);
		expect(call?.keyframes).toEqual([
			{ image: 'wide', at_seconds: 0 },
			{ image: 'dusk', at_seconds: 9 }
		]);
	});

	it('leaves keyframes off when the model named none', async () => {
		const { parseVideoToolCall } = await import('../../src/lib/services/video-tool');
		const serialized = JSON.stringify([
			{
				id: 'v1',
				type: 'function',
				function: { name: 'generate_video', arguments: JSON.stringify({ prompt: 'a clip' }) }
			}
		]);
		expect(parseVideoToolCall(serialized)?.keyframes).toBeUndefined();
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

	it('reads the label off generate_image', async () => {
		const { parseImageToolCall } = await import('../../src/lib/services/image-tool');
		const serialized = JSON.stringify([
			{
				id: 'i1',
				type: 'function',
				function: {
					name: 'generate_image',
					arguments: JSON.stringify({ prompt: 'a ridge', label: '  wide  ' })
				}
			}
		]);
		expect(parseImageToolCall(serialized)?.label).toBe('wide');
	});
});
