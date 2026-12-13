/**
 * TURNING THE PICTURES THE AGENT DREW INTO A CLIP'S REFERENCE POINTS.
 *
 * The video endpoint takes `keyframes: [{image, frame}]`, one to four entries,
 * and refuses the combination with `image` or `continue` by name
 * (tools/server/server-video.cpp:1659-1706). So a turn that rendered several
 * stills, looked at them and kept the good ones can hand them over as the shots
 * the clip has to pass through.
 *
 * Pure on purpose: the model names frames by LABEL or by position, and mapping
 * those names onto byte payloads and frame numbers is exactly the part that
 * should be testable without a GPU.
 */

/** One picture the turn produced, in the order it was rendered. */
export interface RenderedArtifact {
	/** What the model called it, when it said. Matched case-insensitively. */
	label?: string;
	/** The full `data:image/png;base64,...` URL the tool returned. */
	dataUrl: string;
}

/** What the model asked for, straight off the tool call. */
export interface KeyframeRequest {
	/** A label, or a 1-based index into the rendered stills, as a string. */
	image: string;
	/** Where it belongs in the clip. Omitted means "spread them evenly". */
	at_seconds?: number;
}

/** What the server takes. */
export interface ResolvedKeyframe {
	image: string;
	frame: number | 'last';
}

export interface KeyframeResolution {
	keyframes: ResolvedKeyframe[];
	/** Why an entry was dropped, for the tool result the model reads. */
	warnings: string[];
}

/**
 * The server's own ceiling for keyframes. Mirrors
 * LLAMA_LTX2_MAX_KEYFRAMES in include/llama-video-diffusion.h. The
 * real bound is the clip's latent timeline (two keyframes cannot share a
 * latent slot, which resolveKeyframes already refuses); this is the rail
 * above it, and the server refuses anything past it with a named 400.
 */
export const MAX_KEYFRAMES = 16;

/**
 * The server's own ceiling for MSR subject references. Mirrors
 * LLAMA_LTX2_MAX_REFERENCES. video-tool.ts re-exports it so the chat
 * tool's schema and parser cannot disagree with the resolver that feeds the
 * request.
 */
export const MAX_REFERENCES = 5;

/**
 * Match the model's request to the byte payload the render produced, the same
 * lookup resolveKeyframes uses, minus the frame arithmetic. Exported so
 * resolveReferenceArtifacts and resolveKeyframes cannot disagree about what a
 * label or a position means.
 */
export function findRenderedArtifact(
	ref: string,
	artifacts: RenderedArtifact[]
): RenderedArtifact | null {
	return findArtifact(ref, artifacts);
}

/**
 * The video tool's `references` list, as base64 the render endpoint takes.
 *
 * A reference is a SUBJECT, not a frame: it belongs at no frame of the clip,
 * so unlike resolveKeyframes there is no timing to derive, only a lookup. The
 * same rules apply for the same reasons: a label wins over a position, a
 * picture used twice is used once and said so, a name nothing rendered is a
 * WARNING rather than a failed turn (the server never sees the model's naming
 * mistakes), and the ceiling is the adapter's trained five.
 */
export function resolveReferenceArtifacts(
	requested: string[],
	artifacts: RenderedArtifact[]
): { references: string[]; warnings: string[] } {
	const warnings: string[] = [];
	if (!Array.isArray(requested) || requested.length === 0) {
		return { references: [], warnings };
	}
	if (artifacts.length === 0) {
		return {
			references: [],
			warnings: ['no pictures had been rendered to use as references']
		};
	}

	const seen = new Set<string>();
	const references: string[] = [];
	for (const entry of requested) {
		if (references.length >= MAX_REFERENCES) {
			warnings.push(`only the first ${MAX_REFERENCES} references were used`);
			break;
		}
		const artifact = findRenderedArtifact(entry, artifacts);
		if (!artifact) {
			warnings.push(`no rendered picture matches "${entry ?? ''}"`);
			continue;
		}
		if (seen.has(artifact.dataUrl)) {
			warnings.push(`"${entry}" was listed twice and used once`);
			continue;
		}
		seen.add(artifact.dataUrl);
		references.push(stripDataUrl(artifact.dataUrl));
	}
	return { references, warnings };
}

/** Keyframe positions land on the 8-frame grid LTX-2.5 samples on. */
const FRAME_GRID = 8;

function stripDataUrl(url: string): string {
	const comma = url.indexOf(',');
	return comma >= 0 ? url.slice(comma + 1) : url;
}

function snapToGrid(frame: number, frames: number): number {
	const clamped = Math.max(0, Math.min(frames - 1, Math.round(frame)));
	return Math.round(clamped / FRAME_GRID) * FRAME_GRID;
}

/**
 * Match one request to one rendered still.
 *
 * A LABEL wins over an index, so a model that labelled a picture "wide" and
 * then asked for "wide" gets that picture even if another turn rendered more
 * since. An index is 1-based because that is how the model was shown them.
 */
function findArtifact(ref: string, artifacts: RenderedArtifact[]): RenderedArtifact | null {
	const wanted = (ref ?? '').trim().toLowerCase();
	if (!wanted) return null;

	const byLabel = artifacts.find((a) => (a.label ?? '').trim().toLowerCase() === wanted);
	if (byLabel) return byLabel;

	if (/^\d+$/.test(wanted)) {
		const index = Number(wanted) - 1;
		if (index >= 0 && index < artifacts.length) return artifacts[index];
	}
	return null;
}

/**
 * Resolve the model's keyframe list against what it actually rendered.
 *
 * Every rule the server would reject on is applied HERE, with a sentence the
 * model can read, because a 400 from the render endpoint reaches the user as a
 * failed turn while a warning reaches them as an explanation.
 */
export function resolveKeyframes(
	requested: KeyframeRequest[],
	artifacts: RenderedArtifact[],
	options: { frames: number; fps: number }
): KeyframeResolution {
	const warnings: string[] = [];
	const frames = Math.max(1, Math.floor(options.frames));
	const fps = Math.max(1, Math.floor(options.fps));

	if (!Array.isArray(requested) || requested.length === 0) {
		return { keyframes: [], warnings };
	}
	if (artifacts.length === 0) {
		return { keyframes: [], warnings: ['no pictures had been rendered to use as keyframes'] };
	}

	const seen = new Set<string>();
	const resolved: ResolvedKeyframe[] = [];

	for (const entry of requested) {
		if (resolved.length >= MAX_KEYFRAMES) {
			warnings.push(`only the first ${MAX_KEYFRAMES} keyframes were used`);
			break;
		}
		const artifact = findArtifact(entry?.image, artifacts);
		if (!artifact) {
			warnings.push(`no rendered picture matches "${entry?.image ?? ''}"`);
			continue;
		}
		if (seen.has(artifact.dataUrl)) {
			warnings.push(`"${entry.image}" was listed twice and used once`);
			continue;
		}
		seen.add(artifact.dataUrl);

		const at =
			typeof entry.at_seconds === 'number' && isFinite(entry.at_seconds) ? entry.at_seconds : null;
		resolved.push({
			image: stripDataUrl(artifact.dataUrl),
			frame: at === null ? -1 : snapToGrid(at * fps, frames)
		});
	}

	if (resolved.length === 0) return { keyframes: [], warnings };

	// UNPLACED FRAMES ARE SPREAD, not stacked at zero. A model that names three
	// pictures and no times means "these three, in order", and three keyframes
	// all at frame 0 is a 400 from the server rather than a clip.
	const unplaced = resolved.filter((k) => k.frame === -1);
	if (unplaced.length > 0) {
		const span = frames - 1;
		let i = 0;
		for (const k of resolved) {
			if (k.frame !== -1) continue;
			k.frame =
				resolved.length === 1
					? 0
					: snapToGrid((span * i) / Math.max(1, resolved.length - 1), frames);
			i++;
		}
	}

	resolved.sort((a, b) => (a.frame as number) - (b.frame as number));

	// The first keyframe is frame 0 or the render has no start to condition on.
	if ((resolved[0].frame as number) !== 0) resolved[0].frame = 0;

	// Two keyframes on the same grid slot is a refusal; nudge the later one on.
	for (let i = 1; i < resolved.length; i++) {
		const previous = resolved[i - 1].frame as number;
		if ((resolved[i].frame as number) <= previous) {
			const next = previous + FRAME_GRID;
			if (next >= frames) {
				warnings.push('a keyframe fell past the end of the clip and was dropped');
				resolved.splice(i, 1);
				i--;
				continue;
			}
			resolved[i].frame = next;
		}
	}

	return { keyframes: resolved, warnings };
}
