// ── Forecast Request / Response Types ────────────────────────────────────────
// Endpoint contract: POST /v1/forecast
// Response: {horizon, quantile_levels, forecasts:[{id, quantiles, mean}]}
// Errors: {error:{message, type, code}}

export interface ForecastSeries {
	/** Unique identifier for this series */
	id: string;
	/** Role of this series in the forecast */
	role: 'target' | 'past_covariate' | 'future_covariate';
	/** Data type hint; defaults to 'numeric' */
	dtype?: 'numeric' | 'categorical';
	/**
	 * Historical observations.
	 * - Numeric series: numbers or null (null = missing/NaN — server handles missing internally).
	 * - Categorical series: strings or null (string values are sent as-is to the server).
	 */
	values: (number | string | null)[];
	/**
	 * Known future values for the future_covariate role (null = missing).
	 * Optional: a missing or short future is NaN-padded server-side, not rejected;
	 * length should equal the forecast horizon.
	 * - Numeric: numbers or null.
	 * - Categorical: strings or null.
	 */
	future?: (number | string | null)[];
}

export interface ForecastRequest {
	/** Forecast horizon (1..MAX_HORIZON). Required. */
	horizon: number;
	/** Context length for encoder (1..MAX_CONTEXT). Defaults to 2048. */
	context_length?: number;
	/** Enable cross-series learning (multivariate group) */
	cross_learning?: boolean;
	/** Default integer group id applied to all series (per-series group_id overrides) */
	group_id?: number;
	/** Quantile levels in [0,1]; omit or [] for native 21 levels */
	quantile_levels?: number[];
	/** Series to forecast (at least one target required) */
	series: ForecastSeries[];
	/**
	 * Optional collection ID — when set, the server forecasts using that
	 * collection's fine-tuned model instead of the base Chronos-2 model.
	 * Omit (or leave undefined) to use the base model.
	 */
	collection?: string;
}

export interface ForecastResult {
	/** Series identifier (matches request series id) */
	id: string;
	/** Quantile predictions keyed by level formatted as "%.4g", length = horizon */
	quantiles: Record<string, (number | null)[]>;
	/** Mean prediction, length = horizon (null where non-finite) */
	mean: (number | null)[];
}

export interface ForecastResponse {
	/** Requested horizon */
	horizon: number;
	/** Quantile levels present in this response */
	quantile_levels: number[];
	/** Per-target forecast results */
	forecasts: ForecastResult[];
	/**
	 * Identifies which model served this forecast.
	 * - "base" — the base Chronos-2 model was used.
	 * - "collection:<id>" — the fine-tuned model for collection <id> was used.
	 */
	served_model?: string;
}

// ── Chronos Model Management Types ───────────────────────────────────────────
// Endpoints: /v1/chronos/models/{status,load,unload}

export interface ChronosModelStatus {
	/** Whether a model is currently loaded (server field: model_loaded) */
	model_loaded: boolean;
	/** Path of the loaded model (when model_loaded = true) */
	model_path?: string;
	/** Whether a forecast is currently in-flight */
	is_forecasting?: boolean;
	/** Compute backend the engine is configured to use (cpu, auto, vulkan, rocm, cuda) */
	backend?: string;
}
