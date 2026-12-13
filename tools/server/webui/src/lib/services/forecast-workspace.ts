import type { ForecastRequest, ForecastResponse, ForecastSeries } from '$lib/types/forecast';

export const FORECAST_WORKSPACE_KEY = 'llama-forecast-workspace-v1';
export const MAX_SAVED_FORECASTS = 20;
export interface ForecastDraft {
	seriesValues: (number | null)[];
	seriesId: string;
	covariates: ForecastSeries[];
	selectedCollectionId: string;
	compareWithBase: boolean;
	horizon: number;
	contextLength: number;
	crossLearning: boolean;
	quantileMode: 'native' | '10-50-90' | '5-50-95' | 'median-only';
}
export interface SavedForecast {
	id: string;
	createdAt: string;
	request: ForecastRequest;
	response: ForecastResponse;
	baseResponse: ForecastResponse | null;
	latencyMs: number | null;
	baseLatencyMs: number | null;
	compareError: string | null;
	modelPath: string | null;
	draft: ForecastDraft;
}
export interface ForecastWorkspaceData {
	version: 1;
	draft: ForecastDraft;
	runs: SavedForecast[];
}
export function emptyForecastDraft(): ForecastDraft {
	return {
		seriesValues: [],
		seriesId: 'series-1',
		covariates: [],
		selectedCollectionId: '',
		compareWithBase: false,
		horizon: 16,
		contextLength: 2048,
		crossLearning: false,
		quantileMode: 'native'
	};
}
const record = (v: unknown): v is Record<string, unknown> =>
	typeof v === 'object' && v !== null && !Array.isArray(v);
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const numeric = (v: unknown): boolean =>
	Array.isArray(v) && v.every((n) => n === null || finite(n));
const series = (v: unknown): boolean =>
	record(v) &&
	typeof v.id === 'string' &&
	['target', 'past_covariate', 'future_covariate'].includes(String(v.role)) &&
	(v.dtype === undefined || v.dtype === 'numeric' || v.dtype === 'categorical') &&
	Array.isArray(v.values) &&
	v.values.every(
		(n) => n === null || finite(n) || (v.dtype === 'categorical' && typeof n === 'string')
	) &&
	(v.future === undefined ||
		(Array.isArray(v.future) &&
			v.future.every(
				(n) => n === null || finite(n) || (v.dtype === 'categorical' && typeof n === 'string')
			)));
export function isForecastDraft(v: unknown): v is ForecastDraft {
	return (
		record(v) &&
		numeric(v.seriesValues) &&
		typeof v.seriesId === 'string' &&
		Array.isArray(v.covariates) &&
		v.covariates.every((s) => series(s) && s.role !== 'target') &&
		typeof v.selectedCollectionId === 'string' &&
		typeof v.compareWithBase === 'boolean' &&
		finite(v.horizon) &&
		finite(v.contextLength) &&
		typeof v.crossLearning === 'boolean' &&
		['native', '10-50-90', '5-50-95', 'median-only'].includes(String(v.quantileMode))
	);
}
function isRequest(v: unknown): v is ForecastRequest {
	return (
		record(v) &&
		finite(v.horizon) &&
		Array.isArray(v.series) &&
		v.series.every(series) &&
		(v.quantile_levels === undefined || numeric(v.quantile_levels)) &&
		(v.context_length === undefined || finite(v.context_length)) &&
		(v.collection === undefined || typeof v.collection === 'string') &&
		(v.cross_learning === undefined || typeof v.cross_learning === 'boolean')
	);
}
function isResponse(v: unknown): v is ForecastResponse {
	return (
		record(v) &&
		finite(v.horizon) &&
		Array.isArray(v.quantile_levels) &&
		v.quantile_levels.every(finite) &&
		Array.isArray(v.forecasts) &&
		v.forecasts.every(
			(f) =>
				record(f) &&
				typeof f.id === 'string' &&
				numeric(f.mean) &&
				record(f.quantiles) &&
				Object.values(f.quantiles).every(numeric)
		) &&
		(v.served_model === undefined || typeof v.served_model === 'string')
	);
}
function isRun(v: unknown): v is SavedForecast {
	return (
		record(v) &&
		typeof v.id === 'string' &&
		typeof v.createdAt === 'string' &&
		Number.isFinite(Date.parse(v.createdAt)) &&
		isRequest(v.request) &&
		isResponse(v.response) &&
		(v.baseResponse === null || isResponse(v.baseResponse)) &&
		(v.latencyMs === null || finite(v.latencyMs)) &&
		(v.baseLatencyMs === null || finite(v.baseLatencyMs)) &&
		(v.compareError === null || typeof v.compareError === 'string') &&
		(v.modelPath === null || typeof v.modelPath === 'string') &&
		isForecastDraft(v.draft)
	);
}
/** Storage is optional: private browsing, corrupt records and quota failures must not break work. */
export function readForecastWorkspace(storage: Pick<Storage, 'getItem'>): ForecastWorkspaceData {
	const fallback: ForecastWorkspaceData = { version: 1, draft: emptyForecastDraft(), runs: [] };
	try {
		const value: unknown = JSON.parse(storage.getItem(FORECAST_WORKSPACE_KEY) ?? 'null');
		if (!record(value) || value.version !== 1) return fallback;
		return {
			version: 1,
			draft: isForecastDraft(value.draft) ? value.draft : fallback.draft,
			runs: Array.isArray(value.runs) ? value.runs.filter(isRun).slice(0, MAX_SAVED_FORECASTS) : []
		};
	} catch {
		return fallback;
	}
}
export function writeForecastWorkspace(
	storage: Pick<Storage, 'setItem'>,
	data: ForecastWorkspaceData
): boolean {
	try {
		storage.setItem(FORECAST_WORKSPACE_KEY, JSON.stringify(data));
		return true;
	} catch {
		return false;
	}
}
