import { GenerationsDB } from '$lib/db/generations';
import { GenerationCancelService } from '$lib/services/generation-cancel';
import { ImageGenerationService } from '$lib/services/image-generation';
import { VideoGenerationService } from '$lib/services/video-generation';
import {
	estimateEta,
	getPriorSecondsPerUnit,
	recordRenderRate,
	rateKey,
	type EtaBand
} from '$lib/utils/render-eta';
import type {
	StoredGeneration,
	HistoryGeneration,
	ImageSSEEvent,
	VideoGenerationStatus
} from '$lib/types';

export type ActiveGenerationType = 'image' | 'video';

/**
 * Turn one `/v1/{images,videos}/history` row into the shape the history panels
 * already render.
 *
 * NOTHING IS INVENTED. Every field the server did not send is left undefined, so
 * a record-only row shows "unknown" where a locally-held one shows a number. In
 * particular, image artifact descriptors stay separate from local base64 bytes.
 * Legacy rows and videos can still contain metadata without retained pixels.
 */
export function historyRowToStored(
	row: HistoryGeneration,
	type: ActiveGenerationType
): StoredGeneration {
	const params = (row.params ?? {}) as Record<string, unknown>;
	const adapter =
		params.lora && typeof params.lora === 'object'
			? (params.lora as Record<string, unknown>)
			: undefined;
	const num = (v: unknown): number | undefined =>
		typeof v === 'number' && Number.isFinite(v) ? v : undefined;

	return {
		id: row.id,
		lora:
			adapter &&
			typeof adapter.path === 'string' &&
			typeof adapter.scale === 'number' &&
			Number.isFinite(adapter.scale)
				? { path: adapter.path, scale: adapter.scale }
				: undefined,
		retention: type === 'image' ? row.retention : undefined,
		artifacts: type === 'image' ? row.artifacts : undefined,
		// The video side of `artifacts`: present when the server still holds the
		// mp4, absent when the row is record-only. Carried through so the
		// gallery can fetch a clip this browser never rendered.
		artifact: type === 'video' ? row.artifact : undefined,
		type,
		prompt: row.prompt ?? '',
		negative_prompt: row.negative_prompt ?? '',
		// IMAGES: `params.width`/`params.height` are the numbers that actually
		// governed the render (server-diffusion.cpp writes them from the parsed
		// request), so recovering a size from them is a record, not a guess --
		// and Phase 5's tweak-and-regenerate needs a size to prefill.
		// VIDEO: the request's `size` was discarded by the server (P1-4) and is
		// not in `params` at all, so it stays honestly empty rather than
		// becoming a number reconstructed from a field that never governed
		// anything.
		size:
			type === 'image' && num(params.width) && num(params.height)
				? `${num(params.width)}x${num(params.height)}`
				: '',
		steps: num(params.steps) ?? 0,
		cfg_scale: num(params.cfg_scale) ?? 0,
		seed: num(params.seed) ?? -1,
		sampler:
			params.sampler === 'euler' || params.sampler === 'euler_ancestral'
				? params.sampler
				: undefined,
		eta: num(params.eta),
		created: row.created_at,
		// `frame_count`/`fps` are written by db_generation_complete from what was
		// actually rendered, so they are trustworthy when present and null when
		// the generation never completed.
		frames: row.frame_count ?? null,
		fps: row.fps ?? null,
		image_conditioned: params.image_conditioned === true,
		fromServer: true,
		status: row.status,
		error: row.error ?? undefined,
		// The `model` column. For images it is a filesystem path
		// (diffusion_ctx.get_model_path()); the Gallery displays the basename
		// and filters on the whole string, so both spellings still group.
		model: row.model || undefined
	};
}

export interface ActiveGeneration {
	generationId?: string;
	type: ActiveGenerationType;
	prompt: string;
	progress: number;
	step: number;
	totalSteps: number;
	preview?: string;
	/** Wall clock at which this render started, for the elapsed timer (P2-1). */
	startedAt: number;
	/** `steps x frames x megapixels`, for the learned per-model rate. */
	units?: number;
	/** Which model's rate table this render contributes to and reads from. */
	modelKey?: string;
	/** The band currently on screen. Held so a revision inside it does not jitter. */
	etaBand?: EtaBand | null;
	/**
	 * When `etaBand` was issued. The band is a DEADLINE, not a countdown: the
	 * displayed remaining time is `band - (now - etaSetAt)`, which decreases
	 * once a second by construction between revisions.
	 */
	etaSetAt?: number;
}

class GenerationActivityStore {
	activeGeneration = $state<ActiveGeneration | null>(null);
	recentGenerations = $state<StoredGeneration[]>([]);
	isExpanded = $state(false);
	isBarVisible = $state(false);

	private hideTimeout: ReturnType<typeof setTimeout> | null = null;

	// ── The PERSISTED lists the history panels read ──────────────────────────
	//
	// P0-5. The Image and Video sidebars read `imageGenerations()` /
	// `videoGenerations()`, which are the generation stores' IN-MEMORY arrays --
	// so a finished render, already written to IndexedDB and already rehydrated
	// into `recentGenerations` on boot, vanished from its own history panel the
	// moment the page reloaded, while the model dropdown was faithfully
	// preserved. The data never went anywhere; nothing read it back.
	//
	// These are the same records, filtered by type, off the array this store
	// rehydrates in its constructor.
	get images(): StoredGeneration[] {
		return this.recentGenerations.filter((g) => g.type === 'image');
	}

	get videos(): StoredGeneration[] {
		return this.recentGenerations.filter((g) => g.type === 'video');
	}

	/**
	 * Set while this store is following a render it did NOT start -- one that was
	 * already running on the server when this page loaded. The generation stores
	 * poll for the renders they own; this poll exists only for the orphan case,
	 * and stops the moment the server says the render is over.
	 */
	private adoptedPoll: ReturnType<typeof setInterval> | null = null;
	private pendingImages = new Set<string>();
	private recoveryPoll: ReturnType<typeof setInterval> | null = null;
	private recoveryInFlight = false;

	/** Follow the durable ID independently of the connection and the sampler's idle flag. */
	trackImageGeneration(id: string, active = true): void {
		if (!/^img-[A-Za-z0-9]{32}$/.test(id)) return;
		if (active && this.activeGeneration?.type === 'image' && !this.activeGeneration.generationId)
			this.activeGeneration.generationId = id;
		this.pendingImages.add(id);
		if (!this.recoveryPoll)
			this.recoveryPoll = setInterval(() => {
				void this.recoverPendingImages();
			}, 1000);
	}

	private mergeImageManifest(row: HistoryGeneration): void {
		const record = historyRowToStored(row, 'image');
		const local = this.recentGenerations.find((g) => g.id === record.id);
		// A history request begun earlier must not regress a known terminal manifest.
		if (
			record.status === 'pending' &&
			(local?.status === 'completed' || local?.status === 'failed')
		)
			return;
		const merged =
			local && !local.fromServer
				? {
						...record,
						...local,
						retention: record.retention,
						artifacts: record.artifacts,
						status: record.status,
						error: record.error
					}
				: record;
		this.recentGenerations = this.capped([
			merged,
			...this.recentGenerations.filter((g) => g.id !== record.id)
		]);
		this.isBarVisible = true;
	}

	private async recoverPendingImages(): Promise<void> {
		if (this.recoveryInFlight) return;
		this.recoveryInFlight = true;
		try {
			for (const id of [...this.pendingImages]) {
				try {
					const row = await ImageGenerationService.getGeneration(id);
					if (!row) {
						this.pendingImages.delete(id);
						this.historyError = `Generation ${id} is not retained on this server.`;
						continue;
					}
					this.mergeImageManifest(row);
					this.historyError = null;
					if (row.status !== 'pending') {
						this.pendingImages.delete(id);
						if (this.activeGeneration?.generationId === id) {
							this.clearActive();
							if (this.adoptedPoll) clearInterval(this.adoptedPoll);
							this.adoptedPoll = null;
						}
					}
				} catch (error) {
					// A transient network/auth failure is not a terminal manifest.
					this.historyError = error instanceof Error ? error.message : String(error);
				}
			}
		} finally {
			this.recoveryInFlight = false;
			if (this.pendingImages.size === 0 && this.recoveryPoll) {
				clearInterval(this.recoveryPoll);
				this.recoveryPoll = null;
			}
		}
	}

	constructor() {
		// Ordered, not raced: the server merge deduplicates against what is
		// already in memory, so the local records -- the ones that actually hold
		// the pixels -- must be loaded first or every generation this browser
		// performed would be admitted a second time as a record-only row.
		void this.loadFromDB().then(() => this.loadServerHistory());
		void this.reconcileWithServer();
	}

	/**
	 * Adopt a render that is already in flight on the server.
	 *
	 * P0-5, second half. A refresh mid-render left the page showing the cold
	 * empty state while the GPU was 90 seconds into a three-minute job, and a
	 * second tab opened during a render showed the same nothing -- the progress
	 * state lived only in the tab that issued the request. The server has known
	 * the answer the whole time: /v1/images/status and /v1/videos/status both
	 * report is_generating with a live step count. This asks them once on boot
	 * and, if something is running, follows it to completion.
	 *
	 * Never overrides a generation this client started; that one has its own
	 * poll and its own prompt text.
	 */
	async reconcileWithServer(): Promise<void> {
		if (typeof window === 'undefined') return;
		if (this.activeGeneration) return;

		const [image, video] = await Promise.allSettled([
			ImageGenerationService.getStatus(),
			VideoGenerationService.getStatus()
		]);

		// THE PROMPT IS NOT GUESSED. Neither status endpoint returns it, and
		// inventing one would misattribute somebody's render; the label says what
		// is actually known.
		const orphaned = 'Generation in progress (started before this page loaded)';

		// NO ELAPSED CLOCK FOR AN ADOPTED RENDER, AND THAT IS THE HONEST ANSWER.
		// Neither status endpoint reports when the job started, so this page
		// cannot know. `startedAt: 0` marks it as unknown and the readout says
		// "started before this page loaded" rather than counting up from a zero
		// that would be a fabrication -- a fresh 0:00 over a job three minutes in
		// is worse than no clock. The ETA still works: it is derived from
		// PROGRESS, which the server does report.
		if (video.status === 'fulfilled' && video.value.is_generating) {
			this.setActive('video', orphaned, { startedAt: 0 });
			this.updateVideoProgress(video.value);
			this.followAdopted('video');
			return;
		}
		if (image.status === 'fulfilled' && image.value.is_generating) {
			this.setActive('image', orphaned, { startedAt: 0 });
			if (image.value.generation_id) this.trackImageGeneration(image.value.generation_id);
			this.updateImageProgress({
				step: image.value.current_step,
				total_steps: image.value.total_steps,
				progress: image.value.progress
			});
			this.followAdopted('image');
		}
	}

	private followAdopted(type: ActiveGenerationType): void {
		if (this.adoptedPoll) clearInterval(this.adoptedPoll);
		this.adoptedPoll = setInterval(async () => {
			try {
				if (type === 'video') {
					const status = await VideoGenerationService.getStatus();
					if (!status.is_generating) return this.stopFollowing();
					this.updateVideoProgress(status);
				} else {
					const status = await ImageGenerationService.getStatus();
					if (!this.activeGeneration?.generationId && status.generation_id)
						this.trackImageGeneration(status.generation_id);
					if (this.activeGeneration?.generationId) {
						// A subsequent render may start between polls. Its steps are not ours.
						if (
							!status.is_generating ||
							status.generation_id !== this.activeGeneration.generationId
						)
							return;
					} else if (!status.is_generating) return this.stopFollowing();
					this.updateImageProgress({
						step: status.current_step,
						total_steps: status.total_steps,
						progress: status.progress
					});
				}
			} catch {
				// A failed poll is not evidence the render ended; keep following.
			}
		}, 1000);
	}

	private stopFollowing(): void {
		if (this.adoptedPoll) {
			clearInterval(this.adoptedPoll);
			this.adoptedPoll = null;
		}
		// The result itself arrives through the tab that issued the request, or
		// through /history. All this poll can honestly do is stop claiming the
		// render is still running.
		this.clearActive();
		// Whatever finished while we were away is in IndexedDB if this client
		// wrote it, and in the server's history either way -- so re-read both.
		// The second is what lets a tab that merely WATCHED a render see the
		// finished generation appear, rather than only the tab that issued it.
		void this.loadFromDB().then(() => this.loadServerHistory());
	}

	/**
	 * The in-memory ceiling, PER TYPE, applied by every path that puts rows in
	 * this array.
	 *
	 * Phase-5 review finding 5 (MEDIUM): this slice used to live only in
	 * `addCompleted`. `loadFromDB` took the whole table and `loadServerHistory`
	 * appended with no slice at all, so the real ceiling was about 350 rows —
	 * a number nothing in the code stated and the Gallery's "N of M" counter
	 * implied was the whole history. One function, three callers, so the cap is
	 * a fact about the store rather than a fact about one method.
	 *
	 * PER TYPE because the array holds both: a mixed cap chosen by whichever
	 * generation finished last let one completed video evict 150 images.
	 */
	static readonly MAX_IMAGES = 200;
	static readonly MAX_VIDEOS = 50;

	private capped(rows: StoredGeneration[]): StoredGeneration[] {
		const sorted = [...rows].sort((a, b) => b.created - a.created);
		const images = sorted.filter((g) => g.type !== 'video').slice(0, GenerationActivityStore.MAX_IMAGES);
		const videos = sorted.filter((g) => g.type === 'video').slice(0, GenerationActivityStore.MAX_VIDEOS);
		return [...images, ...videos].sort((a, b) => b.created - a.created);
	}

	/**
	 * True when the store is holding every row it was offered. False means the
	 * list is a truncation and anything counting it must say so — see the
	 * Gallery's "most recent N" copy.
	 */
	truncated = $state(false);

	private async loadFromDB(): Promise<void> {
		try {
			const all = await GenerationsDB.getAll();
			this.recentGenerations = this.capped(all);
			if (this.recentGenerations.length < all.length) this.truncated = true;
			if (this.recentGenerations.length > 0) {
				this.isBarVisible = true;
			}
		} catch (err) {
			console.error('Failed to load generations from DB:', err);
		}
	}

	// ── ELAPSED AND ETA (P2-1) ───────────────────────────────────────────────
	//
	// A three-to-fifteen minute render with no clock and no estimate, on a page
	// holding every input needed for both. `nowMs` is the ticking half: a
	// one-second heartbeat that runs ONLY while something is rendering, so the
	// elapsed readout advances even when the server sends no progress at all --
	// which is the case that used to look identical to a hang.
	nowMs = $state(Date.now());
	private tick: ReturnType<typeof setInterval> | null = null;

	private startTicking(): void {
		if (this.tick) return;
		this.nowMs = Date.now();
		this.tick = setInterval(() => {
			this.nowMs = Date.now();
		}, 1000);
	}

	private stopTicking(): void {
		if (this.tick) {
			clearInterval(this.tick);
			this.tick = null;
		}
	}

	/**
	 * Milliseconds since the active render began.
	 *
	 * NULL, NOT ZERO, WHEN IT IS NOT KNOWN. An adopted render (one already
	 * running when this page loaded) has no start time this client can see, and
	 * returning 0 would render as a 0:00 clock over a job that may be minutes
	 * old. Null renders as an explicit "started before this page loaded".
	 */
	get elapsedMs(): number | null {
		const g = this.activeGeneration;
		if (!g || !g.startedAt) return null;
		return Math.max(0, this.nowMs - g.startedAt);
	}

	setActive(
		type: ActiveGenerationType,
		prompt: string,
		work?: { units?: number; modelKey?: string; startedAt?: number }
	): void {
		if (this.hideTimeout) {
			clearTimeout(this.hideTimeout);
			this.hideTimeout = null;
		}
		this.activeGeneration = {
			type,
			prompt,
			progress: 0,
			step: 0,
			totalSteps: 0,
			// `startedAt` is a parameter because an ADOPTED render did not start
			// now -- it was already running when this page loaded. Passing Date.now()
			// for one would show a fresh 0:00 clock over a job ninety seconds in,
			// which is a worse lie than showing nothing.
			startedAt: work?.startedAt ?? Date.now(),
			units: work?.units,
			modelKey: work?.modelKey,
			etaBand: null
		};
		this.isBarVisible = true;
		this.startTicking();
	}

	/**
	 * Recompute the band from whatever evidence exists now.
	 *
	 * Called on every progress update rather than on a timer, because a revision
	 * is only meaningful when new evidence has arrived. Between updates the
	 * displayed countdown ticks down against `nowMs` on its own.
	 */
	private refreshEta(): void {
		const g = this.activeGeneration;
		if (!g) return;
		const band = estimateEta({
			progress: g.progress,
			// An adopted render's elapsed time is unknown, so it contributes no
			// measured rate and the estimate falls back to the stored prior --
			// which is correct: this client has not observed any of this render.
			elapsedMs: g.startedAt ? Math.max(0, this.nowMs - g.startedAt) : 0,
			priorSecondsPerUnit: getPriorSecondsPerUnit(g.modelKey),
			units: g.units,
			previous: g.etaBand
		});
		// `deadline` semantics: the band is stored once and counted down against
		// the clock, so the number on screen decreases every second whether or
		// not the server said anything. It is replaced only when an estimate
		// leaves it -- see estimateEta's rule 4.
		if (!band) return;
		// An unrevised band keeps its issue time, so the countdown carries on
		// rather than restarting at every poll.
		const keep = !band.revised && g.etaBand != null && g.etaSetAt != null;
		this.activeGeneration = {
			...g,
			etaBand: band,
			etaSetAt: keep ? g.etaSetAt : this.nowMs
		};
	}

	/**
	 * The band as it should be shown RIGHT NOW: the issued band minus the time
	 * that has passed since it was issued. Null when nothing can honestly be
	 * said yet, in which case the caller shows the elapsed clock alone.
	 */
	get currentEta(): EtaBand | null {
		const g = this.activeGeneration;
		if (!g?.etaBand || g.etaSetAt == null) return null;
		const since = Math.max(0, (this.nowMs - g.etaSetAt) / 1000);
		return {
			...g.etaBand,
			lowSeconds: Math.max(0, g.etaBand.lowSeconds - since),
			highSeconds: Math.max(0, g.etaBand.highSeconds - since)
		};
	}

	updateImageProgress(event: ImageSSEEvent): void {
		if (!this.activeGeneration || this.activeGeneration.type !== 'image') return;
		this.nowMs = Date.now();
		// VALIDATED HERE TOO (review finding 4). An SSE frame without `progress`
		// used to reach the estimator as undefined and render "~NaN:NaN left".
		// `estimateEta` refuses non-numbers as well; this keeps the store's own
		// state a number so the progress bar cannot inherit the same problem.
		const p = Number.isFinite(event.progress) ? Math.min(1, Math.max(0, event.progress)) : 0;
		this.activeGeneration = {
			...this.activeGeneration,
			progress: p,
			step: event.step,
			totalSteps: event.total_steps,
			preview: event.preview ?? this.activeGeneration.preview
		};
		// The image status endpoint's eta_seconds is `(total - current) * 1.0f`
		// -- a placeholder that assumes one second per step and is not measured
		// against anything. `estimateEta` no longer HAS a parameter for it, and
		// the 'server' basis is gone entirely (Phase 3 review, finding 3): a
		// dead branch justified by a false comment is how it gets wired up.
		this.refreshEta();
	}

	updateVideoProgress(status: VideoGenerationStatus): void {
		if (!this.activeGeneration || this.activeGeneration.type !== 'video') return;
		this.nowMs = Date.now();
		// Video callbacks count denoising steps, not decoded output frames.
		const totalProgress = Number.isFinite(status.progress)
			? status.progress
			: status.total_steps > 0
				? status.current_step / status.total_steps
				: 0;
		this.activeGeneration = {
			...this.activeGeneration,
			progress: Math.min(1, Math.max(0, totalProgress)),
			step: status.current_step,
			totalSteps: status.total_steps
		};
		// The video endpoint's eta_seconds is `remaining_work * 2.0f` -- also a
		// hardcoded rate, not a measurement. It is no longer carried onto the
		// active record either: Phase 3 claimed it was "kept for anyone who wants
		// it", and the review found that a globally-mounted GenerationActivityBar
		// already wanted it and was rendering it as a precise figure beside the
		// honest band. Nothing in the product reads it now, so nothing keeps it.
		this.refreshEta();
	}

	/**
	 * Record a finished generation, in memory and in IndexedDB.
	 *
	 * REJECTS ON A STORAGE FAILURE, AND THE CALLER MUST CATCH (Phase 1 review
	 * F4). It used to be called as a floating promise, so a `QuotaExceededError`
	 * -- 50 base64 videos is a realistic exposure, since the store is bounded by
	 * count and not by bytes -- became an unhandled rejection and the artifact
	 * silently never appeared in history.
	 *
	 * THE IN-MEMORY UPDATE AND THE BAR STATE HAPPEN EITHER WAY. Ordering matters:
	 * if the throw came first, a failed write would also leave the progress bar
	 * pinned at 100% forever and the generation absent from the visible list. The
	 * user gets the record on screen and a message saying it is not durable,
	 * which is strictly more than they got before.
	 */
	async addCompleted(generation: StoredGeneration): Promise<void> {
		if (generation.type === 'image') {
			generation.status = 'completed';
			this.pendingImages.delete(generation.id);
		}
		// LEARN THE RATE BEFORE CLEARING THE RENDER THAT PRODUCED IT (P2-1).
		// This is where "per-model rates are knowable from history" becomes true:
		// every finished render contributes seconds-per-work-unit for its model,
		// and the next render of that model opens with an estimate instead of a
		// blank field. Wrapped because a broken localStorage must not lose the
		// artifact -- that is the exact failure mode Phase 2's F4 fixed.
		const active = this.activeGeneration;
		if (active?.units && active.modelKey) {
			try {
				recordRenderRate(active.modelKey, active.units, Date.now() - active.startedAt);
			} catch {
				/* a lost rate costs one later estimate; a lost render costs the user */
			}
		}

		this.recentGenerations = this.capped([
			generation,
			...this.recentGenerations.filter((row) => row.id !== generation.id)
		]);

		this.activeGeneration = null;
		this.stopTicking();

		this.hideTimeout = setTimeout(() => {
			if (!this.isExpanded) {
				this.isBarVisible = false;
			}
		}, 5000);

		await GenerationsDB.add(generation);
	}

	// ── Server-side history (P1-12) ──────────────────────────────────────────
	//
	// `GET /v1/images/history` and `GET /v1/videos/history` have existed, DB
	// backed, since they were written, and the webui referenced neither -- so
	// "history" meant one browser's IndexedDB. Clear site data and a fleet's
	// worth of renders was gone; open the console from a second machine and it
	// had never existed.
	//
	// Null means the SERVER HAS NO DATABASE (501), which is a supported
	// configuration and not an error. A string is a real failure worth showing.

	/** Set when the server has persistence but the fetch failed. */
	historyError = $state<string | null>(null);
	/** False when the server answered 501: local history is all there is. */
	serverHistoryAvailable = $state<boolean | null>(null);

	/**
	 * Merge the server's record of past generations into the visible history.
	 *
	 * DEDUPLICATED ON (type, created, prompt), which is an exact key rather than
	 * a heuristic: a local record's `created` is copied verbatim from the same
	 * `created` value the handler wrote into the DB row's `created_at`, in the
	 * same request. Where both exist the LOCAL one wins, because only it holds
	 * the pixels -- the server stores the row, never the artifact bytes.
	 *
	 * Server-only rows are admitted as records, flagged `fromServer`, with no
	 * thumbnail and no data. That is the honest rendering of "this generation
	 * happened on this server and its output is not in this browser", and it is
	 * what makes a cleared browser store recover its history instead of reading
	 * "No generations yet".
	 *
	 * CRASH ROWS ARE CARRIED THROUGH, NOT HIDDEN. A row the server's startup
	 * sweep failed (P1-14) arrives with `status: 'failed'` and its reason; a row
	 * still 'pending' belongs to a render in flight right now. Both are shown as
	 * what they are.
	 */
	/**
	 * Phase-5 review finding 6 (MEDIUM). Three uncoordinated callers — the
	 * store constructor, `stopFollowing`, and the Gallery's Refresh button —
	 * and the `seen` set is snapshotted BEFORE two awaited fetches while the
	 * append lands after. Two overlapping invocations therefore both admit the
	 * same server rows and both append them, and the Gallery's grid is keyed on
	 * `generation.id`, so a duplicated id raises Svelte's `each_key_duplicate`:
	 * a blank screen, not a cosmetic double. Realistic trigger is pressing
	 * Refresh while an adopted render finishes.
	 *
	 * One in-flight promise, shared by every caller. A second call joins the
	 * first rather than racing it.
	 */
	private historyInFlight: Promise<void> | null = null;
	private deletedIds = new Set<string>();

	async loadServerHistory(): Promise<void> {
		if (typeof window === 'undefined') return;
		if (this.historyInFlight) return this.historyInFlight;

		this.historyInFlight = this.loadServerHistoryOnce().finally(() => {
			this.historyInFlight = null;
		});
		return this.historyInFlight;
	}

	private async loadServerHistoryOnce(): Promise<void> {
		try {
			const [images, videos] = await Promise.all([
				VideoGenerationService.getHistory('images'),
				VideoGenerationService.getHistory('videos')
			]);

			if (images === null && videos === null) {
				this.serverHistoryAvailable = false;
				return;
			}
			this.serverHistoryAvailable = true;
			this.historyError = null;

			// Server IDs identify renders; prompt/timestamp collisions are distinct images.
			// Refresh matching metadata while preserving this browser's local pixels.
			const records = new Map(this.recentGenerations.map((g) => [g.id, g]));
			for (const [kind, rows] of [
				['image', images],
				['video', videos]
			] as const) {
				for (const row of rows ?? []) {
					if (this.deletedIds.has(row.id) || ('deleted' in row && row.deleted)) {
						records.delete(row.id);
						await GenerationsDB.remove(row.id);
						continue;
					}
					const record = historyRowToStored(row, kind);
					// Video responses still use browser IDs; retain their existing fallback.
					if (
						kind === 'video' &&
						[...records.values()].some(
							(g) =>
								g.type === 'video' &&
								g.id !== record.id &&
								!g.fromServer &&
								g.created === record.created &&
								g.prompt === record.prompt
						)
					)
						continue;
					const local = records.get(record.id);
					if (
						record.status === 'pending' &&
						(local?.status === 'completed' || local?.status === 'failed')
					)
						continue;
					records.set(
						record.id,
						local && !local.fromServer
							? {
									...record,
									...local,
									model: record.model || local.model,
									lora: record.lora ?? local.lora,
									retention: record.retention,
									artifacts: record.artifacts,
									status: record.status,
									error: record.error
								}
							: record
					);
				}
			}

			const merged = [...records.values()];
			this.recentGenerations = this.capped(merged);
			for (const row of this.recentGenerations) {
				if (row.type === 'image' && row.status === 'pending' && row.retention)
					this.trackImageGeneration(row.id, false);
			}
			if (this.recentGenerations.length < merged.length) this.truncated = true;
			this.isBarVisible = this.recentGenerations.length > 0;
		} catch (err) {
			// A server WITH persistence that could not answer. Recorded rather
			// than swallowed -- silent history is the defect this replaces --
			// but never fatal: local history still renders.
			this.serverHistoryAvailable = true;
			this.historyError = err instanceof Error ? err.message : String(err);
		}
	}

	clearActive(): void {
		this.activeGeneration = null;
		this.stopTicking();
	}

	async cancelActive(): Promise<void> {
		if (!this.activeGeneration) return;
		try {
			if (this.activeGeneration.type === 'image') {
				await GenerationCancelService.cancelImage();
			} else {
				await GenerationCancelService.cancelVideo();
			}
		} catch (err) {
			console.error('Cancel request failed:', err);
		}
	}

	async deleteGeneration(id: string): Promise<void> {
		const generation = this.recentGenerations.find((g) => g.id === id);
		if (generation?.type === 'image' && (generation.fromServer || generation.artifacts?.length)) await ImageGenerationService.deleteGeneration(id);
		// A video row exists on the server for every render this server
		// recorded, whether or not this browser still holds the bytes; only
		// the server can make it stay gone.
		// Only ids this SERVER issued can be deleted there. A clip rendered in
		// this browser carries a client-side UUID (video-generation store), and
		// the route refuses it by name; the row is local-only, so removing it
		// from IndexedDB below is the whole job.
		if (generation?.type === 'video' && /^vid-[A-Za-z0-9]+$/.test(id)) {
			await VideoGenerationService.deleteGeneration(id);
		}
		this.deletedIds.add(id);
		await GenerationsDB.remove(id);
		this.recentGenerations = this.recentGenerations.filter((g) => g.id !== id);
	}

	async clearAll(): Promise<void> {
		const serverRows = this.recentGenerations.filter((g) => g.type === 'image' && (g.fromServer || g.artifacts?.length));
		for (const row of serverRows) await this.deleteGeneration(row.id);
		await GenerationsDB.clearAll();
		this.recentGenerations = [];
	}

	/**
	 * Clear one type's history, from IndexedDB AND from memory.
	 *
	 * The sidebars' "Clear all" used to call the generation stores'
	 * clearGenerations(), which emptied a volatile array and left IndexedDB
	 * untouched -- so the entries the user deleted came back on the next reload,
	 * and were visible in the gallery the whole time.
	 */
	async clearByType(type: ActiveGenerationType): Promise<{ deleted: number; kept: number }> {
		// BOTH TYPES CLEAR ON THE SERVER TOO. Until 2026-09-14 only images
		// did; the video sidebar's "Clear all" emptied IndexedDB and memory,
		// and every video row came back from /v1/videos/history on the next
		// reload, so the video gallery could not be cleared at all.
		//
		// VIDEOS CLEAR IN ONE CALL, not row by row. A clip rendered in this
		// browser holds a client-side UUID while the server keyed the same
		// render as `vid-...`, and loadServerHistory drops the server row as a
		// duplicate of the local one, so no per-row delete could ever reach it:
		// the rows came back on reload, and the UUID was refused with "Invalid
		// video generation ID" (2026-09-15).
		// ONE SERVER CALL PER TYPE, for both. See the video note above; images
		// had the same two defects (a row whose artifacts were gone answered
		// 404 mid-loop, and the history row survived a successful artifact
		// delete, so cleared images came back on reload).
		if (type === 'video') {
			await VideoGenerationService.deleteAllHistory();
		} else {
			await ImageGenerationService.deleteAllHistory();
		}
		await GenerationsDB.clearByType(type);

		// THE IN-MEMORY LIST IS PRUNED FROM ITSELF, not from the ids Dexie
		// reports. Rows loaded from server history were never in Dexie, so they
		// appear in no delete list and would survive a clear on screen while
		// being gone everywhere else. The rule is the same one the DB applies:
		// this type, unless pinned.
		const doomed = this.recentGenerations.filter((g) => g.type === type && !g.pinned);
		const kept = this.recentGenerations.filter((g) => g.type === type && g.pinned).length;
		for (const row of doomed) this.deletedIds.add(row.id);
		const gone = new Set(doomed.map((g) => g.id));
		this.recentGenerations = this.recentGenerations.filter((g) => !gone.has(g.id));
		return { deleted: doomed.length, kept };
	}

	async setPinned(id: string, pinned: boolean): Promise<void> {
		await GenerationsDB.setPinned(id, pinned);
		const i = this.recentGenerations.findIndex((g) => g.id === id);
		if (i !== -1) this.recentGenerations[i] = { ...this.recentGenerations[i], pinned };
	}

	async setLabels(id: string, labels: string[]): Promise<void> {
		const clean = Array.from(new Set(labels.map((l) => l.trim()).filter(Boolean))).slice(0, 12);
		await GenerationsDB.setLabels(id, clean);
		const i = this.recentGenerations.findIndex((g) => g.id === id);
		if (i !== -1) this.recentGenerations[i] = { ...this.recentGenerations[i], labels: clean };
	}

	toggleExpanded(): void {
		this.isExpanded = !this.isExpanded;
		if (this.isExpanded) {
			this.isBarVisible = true;
			if (this.hideTimeout) {
				clearTimeout(this.hideTimeout);
				this.hideTimeout = null;
			}
		}
	}

	showBar(): void {
		this.isBarVisible = true;
		if (this.hideTimeout) {
			clearTimeout(this.hideTimeout);
			this.hideTimeout = null;
		}
	}

	hideBar(): void {
		this.isBarVisible = false;
		this.isExpanded = false;
	}
}

export const activityStore = new GenerationActivityStore();
