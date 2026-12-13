/**
 * Normalizes a model name by extracting the filename from a path, but preserves Hugging Face repository format.
 *
 * Handles both forward slashes (/) and backslashes (\) as path separators.
 * - If the model name has exactly one slash (org/model format), preserves the full "org/model" name
 * - If the model name has no slash or multiple slashes, extracts just the filename
 * - If the model name is just a filename (no path), returns it as-is.
 *
 * @param modelName - The model name or path to normalize
 * @returns The normalized model name
 *
 * @example
 * normalizeModelName('models/llama-3.1-8b') // Returns: 'llama-3.1-8b' (multiple slashes -> filename)
 * normalizeModelName('C:\\Models\\gpt-4') // Returns: 'gpt-4' (multiple slashes -> filename)
 * normalizeModelName('meta-llama/Llama-3.1-8B') // Returns: 'meta-llama/Llama-3.1-8B' (Hugging Face format)
 * normalizeModelName('simple-model') // Returns: 'simple-model' (no slash)
 * normalizeModelName('  spaced  ') // Returns: 'spaced'
 * normalizeModelName('') // Returns: ''
 */
export function normalizeModelName(modelName: string): string {
	const trimmed = modelName.trim();

	if (!trimmed) {
		return '';
	}

	const segments = trimmed.split(/[\\/]/);

	// If we have exactly 2 segments (one slash), treat it as Hugging Face repo format
	// and preserve the full "org/model" format
	if (segments.length === 2) {
		const [org, model] = segments;
		const trimmedOrg = org?.trim();
		const trimmedModel = model?.trim();

		if (trimmedOrg && trimmedModel) {
			return `${trimmedOrg}/${trimmedModel}`;
		}
	}

	// For other cases (no slash, or multiple slashes), extract just the filename
	const candidate = segments.pop();
	const normalized = candidate?.trim();

	return normalized && normalized.length > 0 ? normalized : trimmed;
}

/**
 * Validates if a model name is valid (non-empty after normalization).
 *
 * @param modelName - The model name to validate
 * @returns true if valid, false otherwise
 */
export function isValidModelName(modelName: string): boolean {
	return normalizeModelName(modelName).length > 0;
}

// ── P3-6: WHAT WE SHOW vs. WHAT THE API WANTS ──────────────────────────────
//
// The diffusion pickers strip `.gguf` / `.safetensors` for display, and the
// API's `model` field wants the filename WITH it. So the string on screen is
// not the string that works, and a user who copies what they can see gets a
// 404 with nothing to explain it. Three files carried their own copy of the
// strip regex, which is how a display convention becomes an undocumented API
// contract in three places at once.
//
// Both halves live here now: what to show, and what to send. Anywhere the
// short name is displayed, `diffusionModelApiId` is what a copy control must
// put on the clipboard.

/** The extensions the pickers hide. One list, not three regexes. */
const MODEL_FILE_EXTENSION = /\.(gguf|safetensors)$/i;

/** The name to SHOW for a diffusion model — filename, extension hidden. */
export function diffusionDisplayName(model: { path?: string; id: string }): string {
	const filename = model.path?.split('/').pop() ?? model.id;
	return filename.replace(MODEL_FILE_EXTENSION, '');
}

/**
 * The exact string the API's `model` field needs — the filename, extension and
 * all. Never the display name, and never the full path: the server indexes by
 * basename.
 */
export function diffusionModelApiId(model: { path?: string; id: string }): string {
	return model.path?.split('/').pop() ?? model.id;
}

/** True when the two differ, i.e. when showing only the short name would mislead. */
export function diffusionNameHidesExtension(model: { path?: string; id: string }): boolean {
	return diffusionDisplayName(model) !== diffusionModelApiId(model);
}
