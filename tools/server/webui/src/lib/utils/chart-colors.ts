/**
 * Chart color contract. The theme defines colors in oklch (app.css), so tokens
 * MUST be used as `var(--x)` — `hsl(var(--x))` is invalid CSS and silently
 * falls back to black/inherit (the gray-on-gray bug this file fixes).
 */
export const CHART_PALETTE = [
	'var(--chart-1)', 'var(--chart-2)', 'var(--chart-3)', 'var(--chart-4)', 'var(--chart-5)'
] as const;
export function seriesColor(i: number): string { return CHART_PALETTE[i % CHART_PALETTE.length]; }
export const PRIMARY = CHART_PALETTE[0];       // median / primary series
export const COMPARE = CHART_PALETTE[1];       // base-model comparison overlay
export const EVAL_COLOR = CHART_PALETTE[3];    // eval-loss series
export const HISTORY = 'var(--foreground)';    // history line (monochrome is correct here)
export const GRID = 'var(--border)';
export const AXIS_TEXT = 'var(--muted-foreground)';
export const POPOVER_BG = 'var(--popover)';
export const POPOVER_BORDER = 'var(--border)';
export const BAND_OPACITY_OUTER = 0.15;        // p10–p90
export const BAND_OPACITY_INNER = 0.28;        // p25–p75
export const MEDIAN_STROKE_WIDTH = 2;
