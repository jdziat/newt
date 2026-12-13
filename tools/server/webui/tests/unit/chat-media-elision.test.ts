import { describe, expect, it } from 'vitest';
import { ChatService } from '../../src/lib/services/chat';
import { AttachmentType } from '../../src/lib/enums';
import type { DatabaseMessage, DatabaseMessageExtra } from '../../src/lib/types/database';

/**
 * A text-only chat model must still be able to DRIVE the image tool: the PNG it
 * produced is consumed by /v1/videos/generations, not by the LLM. Replaying it
 * into the transcript is what broke the loop on Qwen3.5-27B, which has no
 * mmproj and answers the follow-up turn with HTTP 500 "image input is not
 * supported" (observed in live testing).
 */
const message = (extra: DatabaseMessageExtra[]) =>
	({
		id: 'm1',
		convId: 'c1',
		timestamp: 0,
		role: 'assistant',
		content: 'here is your picture',
		extra
	}) as unknown as DatabaseMessage & { extra?: DatabaseMessageExtra[] };

const image: DatabaseMessageExtra = {
	type: AttachmentType.IMAGE,
	name: 'fox.png',
	base64Url: 'data:image/png;base64,AAAA'
} as DatabaseMessageExtra;

const audio: DatabaseMessageExtra = {
	type: AttachmentType.AUDIO,
	name: 'clip.wav',
	base64Data: 'AAAA',
	mimeType: 'audio/wav'
} as DatabaseMessageExtra;

type Part = { type: string; text?: string };

const parts = (m: ReturnType<typeof ChatService.convertDbMessageToApiChatMessageData>): Part[] =>
	Array.isArray(m.content) ? (m.content as unknown as Part[]) : [];

describe('media a model cannot consume', () => {
	it('sends the image to a model that can see (the RED half)', () => {
		const out = parts(
			ChatService.convertDbMessageToApiChatMessageData(message([image]), {
				images: true,
				audio: true
			})
		);
		expect(out.filter((p: Part) => p.type === 'image_url')).toHaveLength(1);
	});

	it('replaces it with a named placeholder for a text-only model', () => {
		const out = parts(
			ChatService.convertDbMessageToApiChatMessageData(message([image]), {
				images: false,
				audio: true
			})
		);
		expect(out.filter((p: Part) => p.type === 'image_url')).toHaveLength(0);
		// Not silently dropped: the model is told an image was there, and which.
		expect(out.map((p: Part) => p.text ?? '').join('')).toContain('fox.png');
		// The base64 must not survive in any form.
		expect(JSON.stringify(out)).not.toContain('AAAA');
	});

	it('does the same for audio', () => {
		const out = parts(
			ChatService.convertDbMessageToApiChatMessageData(message([audio]), {
				images: true,
				audio: false
			})
		);
		expect(out.filter((p: Part) => p.type === 'input_audio')).toHaveLength(0);
		expect(out.map((p: Part) => p.text ?? '').join('')).toContain('clip.wav');
	});

	it('defaults to sending everything when modalities are unknown', () => {
		const out = parts(ChatService.convertDbMessageToApiChatMessageData(message([image, audio])));
		expect(out.filter((p: Part) => p.type === 'image_url')).toHaveLength(1);
		expect(out.filter((p: Part) => p.type === 'input_audio')).toHaveLength(1);
	});
});
