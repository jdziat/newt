import type { VideoGenerationRequest } from '$lib/types/api';

/**
 * CONTINUING A SHOT, rather than starting a new one.
 *
 * The server holds the previous LTX-2.5 render's overlap latents and can start
 * the next clip from them (`continue: true` on /v1/videos/generations). That is
 * a cut-free join in latent space, not two files concatenated, and it is how a
 * shot gets longer than the 2881-frame per-request ceiling.
 *
 * The arithmetic and the request-stripping live here, apart from any component,
 * because both are rules of the SERVER's contract and both are easy to get
 * silently wrong.
 */

/**
 * Frames to ADD for a wanted duration.
 *
 * NOT the 1 + 8k a first clip takes. The carried tail is already in the
 * context, so a continuation supplies only the new span, and the server's rule
 * for it is a positive whole multiple of the model's temporal compression. Send
 * 121 here (the first-clip form) and the request is refused.
 */
export function framesToAddForSeconds(seconds: number, fps: number, temporalCompression: number): number {
	const tc = Math.max(1, Math.floor(temporalCompression));
	const wanted = Math.max(1, Math.round(seconds * fps));
	const units = Math.max(1, Math.round(wanted / tc));
	return units * tc;
}

/**
 * The continuation of `previous`, with everything the server refuses alongside
 * `continue` removed.
 *
 * REMOVING IS THE POINT. The natural way to write this is to spread the
 * previous request and set `continue: true`, and that produces a 400 every
 * time: `image` and `keyframes` are refused by name (frame 0 is already the
 * previous clip's tail), and `size` is refused because a continuation must keep
 * the loaded geometry. What it KEEPS matters just as much -- drop `steps` or
 * `fps` and the continuation renders at a different quality or speed than the
 * shot it is joining.
 */
export function continueRequest(
	previous: VideoGenerationRequest,
	framesToAdd: number
): VideoGenerationRequest {
	const {
		image: _image,
		keyframes: _keyframes,
		size: _size,
		frames: _frames,
		...kept
	} = previous;
	void _image;
	void _keyframes;
	void _size;
	void _frames;
	return { ...kept, continue: true, frames: framesToAdd };
}

/**
 * The model's temporal compression, read off the frame constraint it published.
 *
 * `valid` is every count the loaded model accepts, and for a model with a
 * temporal compression of Tc those counts are 1 + Tc*k -- so the GAP between
 * consecutive entries IS Tc. Derived rather than hardcoded to 8 because that is
 * LTX-2.5's number and not every video model's, and rather than asked for
 * because the server publishes no separate field for it.
 *
 * Falls back to 8 (LTX-2.5) when the list is too short to measure, which is the
 * only architecture `continue` is implemented for today.
 */
export function temporalCompressionFromValid(valid: number[] | undefined | null): number {
	if (!valid || valid.length < 2) return 8;
	const gap = valid[1] - valid[0];
	return gap > 0 ? gap : 8;
}
