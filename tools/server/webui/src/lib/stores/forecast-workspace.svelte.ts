import {
	emptyForecastDraft,
	readForecastWorkspace,
	writeForecastWorkspace,
	MAX_SAVED_FORECASTS,
	type ForecastDraft,
	type SavedForecast
} from '$lib/services/forecast-workspace';

export class ForecastWorkspaceStore {
	draft = $state<ForecastDraft>(emptyForecastDraft());
	runs = $state<SavedForecast[]>([]);
	revision = $state(0);
	storageWarning = $state<string | null>(null);
	selectedRunId = $state<string | null>(null);
	constructor() {
		try {
			if (typeof localStorage !== 'undefined') {
				const saved = readForecastWorkspace(localStorage);
				this.draft = saved.draft;
				this.runs = saved.runs;
			}
		} catch {
			/* Storage is optional. */
		}
	}
	persist() {
		let saved = false;
		try {
			if (typeof localStorage !== 'undefined')
				saved = writeForecastWorkspace(localStorage, {
					version: 1,
					draft: this.draft,
					runs: this.runs
				});
		} catch {
			/* Storage access itself can fail. */
		}
		this.storageWarning = saved
			? null
			: 'Browser storage is unavailable or full. Your forecast work is kept only until this page closes.';
	}
	updateDraft(draft: ForecastDraft) {
		this.draft = draft;
		this.persist();
	}
	replaceDraft(draft = emptyForecastDraft()) {
		this.draft = JSON.parse(JSON.stringify(draft));
		this.revision += 1;
		this.persist();
	}
	saveRun(run: SavedForecast) {
		this.runs = [run, ...this.runs].slice(0, MAX_SAVED_FORECASTS);
		this.selectedRunId = run.id;
		this.persist();
	}
	deleteRun(id: string) {
		this.runs = this.runs.filter((run) => run.id !== id);
		if (this.selectedRunId === id) this.selectedRunId = null;
		this.persist();
	}
}
export const forecastWorkspace = new ForecastWorkspaceStore();
