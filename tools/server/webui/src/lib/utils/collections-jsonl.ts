/**
 * Client-side validation for Chronos-2 JSONL dataset uploads.
 *
 * PURE function — no side effects, no imports from stores/services.
 * Mirrors the server's upload validation so users get instant feedback.
 *
 * JSONL format (one JSON object per non-empty line):
 *   { "id": string, "values": (number | null)[], "covariates"?: [...] }
 *
 * Validation rules (must match server Task-3 rules exactly):
 *   - Each non-empty line must be valid JSON object
 *   - Each line must have a non-empty string `id`
 *   - `id` values must be unique within the file
 *   - Top-level `role` key is rejected (only covariates have roles)
 *   - Each line must have a `values` array of (number | null)
 *   - Optional `covariates` array: each entry must have a `role` string
 *     in {past_covariate, future_covariate, past, future, known_covariate}
 *     (role === "target" is an error: "a covariate's role cannot be 'target'")
 *   - Optional covariate `values` must also be an array of (number | null)
 */

export interface DatasetJsonlValidationResult {
	ok: boolean;
	/** Number of target series (non-empty lines successfully parsed) */
	nSeries: number;
	/** Total data points across all series (sum of all values.length) */
	nTargets: number;
	/** Human-readable per-line error messages; empty when ok === true */
	errors: string[];
}

const VALID_COVARIATE_ROLES = new Set([
	'past_covariate',
	'future_covariate',
	'past',
	'future',
	'known_covariate'
]);

/**
 * Validate a JSONL dataset string and return a preview result.
 *
 * Returns `{ ok: true, nSeries, nTargets, errors: [] }` when valid,
 * or `{ ok: false, nSeries, nTargets, errors: [...] }` with one message per problem.
 *
 * Lines with structural errors (bad JSON, missing id, missing values) are excluded from
 * nSeries / nTargets; lines with only covariate role warnings are still counted.
 */
export function validateDatasetJsonl(text: string): DatasetJsonlValidationResult {
	const errors: string[] = [];
	let nSeries = 0;
	let nTargets = 0;
	const seenIds = new Map<string, number>(); // id → first line number

	const lines = text.split('\n');

	for (let i = 0; i < lines.length; i++) {
		const raw = lines[i].trim();
		if (raw === '') continue; // skip blank / whitespace-only lines

		const lineNum = i + 1;
		let parsed: unknown;

		try {
			parsed = JSON.parse(raw);
		} catch {
			errors.push(`Line ${lineNum}: invalid JSON`);
			continue;
		}

		if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
			errors.push(`Line ${lineNum}: expected a JSON object`);
			continue;
		}

		const obj = parsed as Record<string, unknown>;

		// ── Top-level role rejected ─────────────────────────────────────────────────

		if ('role' in obj) {
			errors.push(
				`Line ${lineNum}: top-level "role" key is not allowed (only covariate entries have roles)`
			);
			continue;
		}

		// ── id required, non-empty string ──────────────────────────────────────────

		if (typeof obj.id !== 'string' || obj.id.trim() === '') {
			errors.push(`Line ${lineNum}: missing or empty "id" (must be a non-empty string)`);
			continue;
		}

		// ── duplicate id detection ─────────────────────────────────────────────────

		const id = obj.id as string;
		if (seenIds.has(id)) {
			errors.push(
				`Line ${lineNum}: duplicate id "${id}" (first seen on line ${seenIds.get(id)})`
			);
			continue;
		}
		seenIds.set(id, lineNum);

		// ── values ─────────────────────────────────────────────────────────────────

		if (!Array.isArray(obj.values)) {
			errors.push(`Line ${lineNum}: missing or non-array "values"`);
			continue; // can't count nSeries / nTargets without a valid values array
		}

		const valuesArr = obj.values as unknown[];
		let valuesOk = true;
		for (let j = 0; j < valuesArr.length; j++) {
			const v = valuesArr[j];
			if (v !== null && typeof v !== 'number') {
				errors.push(
					`Line ${lineNum}: values[${j}] must be a number or null (got ${JSON.stringify(v)})`
				);
				valuesOk = false;
				break; // report only first bad value per line
			}
		}

		// Count even if individual value errors — the structure is valid
		nSeries++;
		nTargets += valuesArr.length;

		if (!valuesOk) continue;

		// ── covariates ──────────────────────────────────────────────────────────────

		if (obj.covariates === undefined) continue;

		if (!Array.isArray(obj.covariates)) {
			errors.push(`Line ${lineNum}: "covariates" must be an array`);
			continue;
		}

		const covariates = obj.covariates as unknown[];
		for (let k = 0; k < covariates.length; k++) {
			const cov = covariates[k];
			const covLabel = `Line ${lineNum}, covariate[${k}]`;

			if (typeof cov !== 'object' || cov === null || Array.isArray(cov)) {
				errors.push(`${covLabel}: must be an object`);
				continue;
			}

			const covObj = cov as Record<string, unknown>;

			// role
			if (typeof covObj.role !== 'string') {
				errors.push(`${covLabel}: missing or non-string "role"`);
				continue;
			}

			if (covObj.role === 'target') {
				errors.push(`${covLabel}: a covariate's role cannot be 'target'`);
			} else if (!VALID_COVARIATE_ROLES.has(covObj.role)) {
				errors.push(
					`${covLabel}: unknown role "${covObj.role}" (must be one of: ${[...VALID_COVARIATE_ROLES].join(', ')})`
				);
			}

			// optional values
			if (covObj.values !== undefined) {
				if (!Array.isArray(covObj.values)) {
					errors.push(`${covLabel}: "values" must be an array`);
				} else {
					const covValues = covObj.values as unknown[];
					for (let j = 0; j < covValues.length; j++) {
						const v = covValues[j];
						if (v !== null && typeof v !== 'number') {
							errors.push(`${covLabel}: values[${j}] must be a number or null`);
							break; // report only first bad value per covariate
						}
					}
				}
			}
		}
	}

	return { ok: errors.length === 0, nSeries, nTargets, errors };
}
