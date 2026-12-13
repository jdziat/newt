import type { ContentPartType, ServerModelStatus, ServerRole } from '$lib/enums';
import type { ChatMessagePromptProgress, ChatRole } from './chat';

export interface ApiChatCompletionToolFunction {
	name: string;
	description?: string;
	parameters: Record<string, unknown>;
}

export interface ApiChatCompletionTool {
	type: 'function';
	function: ApiChatCompletionToolFunction;
}

export interface ApiChatMessageContentPart {
	type: ContentPartType;
	text?: string;
	image_url?: {
		url: string;
	};
	input_audio?: {
		data: string;
		format: 'wav' | 'mp3';
	};
}

export interface ApiContextSizeError {
	code: number;
	message: string;
	type: 'exceed_context_size_error';
	n_prompt_tokens: number;
	n_ctx: number;
}

export interface ApiErrorResponse {
	error:
		| ApiContextSizeError
		| {
				code: number;
				message: string;
				type?: string;
		  };
}

export interface ApiChatMessageData {
	/**
	 * `tool` is wire-only: a tool RESULT is synthesised for the follow-up turn
	 * after a tool runs and is never persisted, so `ChatRole` (which types the
	 * database rows) deliberately does not carry it.
	 */
	role: ChatRole | 'tool';
	content: string | ApiChatMessageContentPart[];
	tool_calls?: ApiChatCompletionToolCall[];
	tool_call_id?: string;
	timestamp?: number;
}

/**
 * Model status object from /models endpoint
 */
export interface ApiModelStatus {
	/** Status value: loaded, unloaded, loading, failed */
	value: ServerModelStatus;
	/** Command line arguments used when loading (only for loaded models) */
	args?: string[];
	/** True on the router's default model (POST /v1/settings) */
	default?: boolean;
}

/** GET/POST /v1/settings (ROUTER mode) */
export interface ApiRouterSettings {
	default_model: string | null;
	/**
	 * The diffusion model the chat's `generate_image` tool renders with, and
	 * the gate on offering that tool at all: `null` means this host has no
	 * image model configured, so the tool must not be sent to the chat model.
	 */
	image_model?: string | null;
	image_lora?: string | null;
	image_lora_scale?: number;
	/**
	 * The video model the chat's `generate_video` tool renders with, and the
	 * gate on offering that tool: `null` means this host has no video model
	 * configured. Separate from `image_model` because a host can hold one and
	 * not the other.
	 */
	video_model?: string | null;
}

/**
 * Model entry from /models endpoint (ROUTER mode)
 * Based on actual API response structure
 */
export interface ApiModelDataEntry {
	/** Model identifier (e.g., "ggml-org/Qwen2.5-Omni-7B-GGUF:latest") */
	id: string;
	/** Model name (optional, usually same as id - not always returned by API) */
	name?: string;
	/** Object type, always "model" */
	object: string;
	/** Owner, usually "llama" */
	owned_by: string;
	/** Creation timestamp */
	created: number;
	/** Whether model files are in HuggingFace cache */
	in_cache: boolean;
	/** Path to model manifest file */
	path: string;
	/** Current status of the model */
	status: ApiModelStatus;
	/** Legacy meta field (may be present in older responses) */
	meta?: Record<string, unknown> | null;
	/**
	 * What the artifact IS, decided server-side from the GGUF's own KV section
	 * and the operator's own preset -- never from the filename (P2-7).
	 * 'chat' | 'embedding' | 'projector' | 'diffusion'. Absent on a pre-Phase-5
	 * server, which is why the client treats absence as 'chat' rather than
	 * hiding everything.
	 */
	kind?: string;
	/** One clause saying why `kind` was chosen, for a UI that hides a row. */
	kind_reason?: string;
	/** OAI-compatible spelling of the same answer: ['completion'] | ['embedding'] | []. */
	capabilities?: string[];
	/** `general.architecture` from the GGUF, when it could be read. */
	architecture?: string;
}

export interface ApiModelDetails {
	name: string;
	model: string;
	modified_at?: string;
	size?: string | number;
	digest?: string;
	type?: string;
	description?: string;
	tags?: string[];
	capabilities?: string[];
	parameters?: string;
	details?: {
		parent_model?: string;
		format?: string;
		family?: string;
		families?: string[];
		parameter_size?: string;
		quantization_level?: string;
	};
}

export interface ApiModelListResponse {
	object: string;
	data: ApiModelDataEntry[];
	models?: ApiModelDetails[];
}

export interface ApiLlamaCppServerProps {
	default_generation_settings: {
		id: number;
		id_task: number;
		n_ctx: number;
		speculative: boolean;
		is_processing: boolean;
		params: {
			n_predict: number;
			seed: number;
			temperature: number;
			dynatemp_range: number;
			dynatemp_exponent: number;
			top_k: number;
			top_p: number;
			min_p: number;
			top_n_sigma: number;
			xtc_probability: number;
			xtc_threshold: number;
			typ_p: number;
			repeat_last_n: number;
			repeat_penalty: number;
			presence_penalty: number;
			frequency_penalty: number;
			dry_multiplier: number;
			dry_base: number;
			dry_allowed_length: number;
			dry_penalty_last_n: number;
			dry_sequence_breakers: string[];
			mirostat: number;
			mirostat_tau: number;
			mirostat_eta: number;
			stop: string[];
			max_tokens: number;
			n_keep: number;
			n_discard: number;
			ignore_eos: boolean;
			stream: boolean;
			logit_bias: Array<[number, number]>;
			n_probs: number;
			min_keep: number;
			grammar: string;
			grammar_lazy: boolean;
			grammar_triggers: string[];
			preserved_tokens: number[];
			chat_format: string;
			reasoning_format: string;
			reasoning_in_content: boolean;
			thinking_forced_open: boolean;
			samplers: string[];
			backend_sampling: boolean;
			'speculative.n_max': number;
			'speculative.n_min': number;
			'speculative.p_min': number;
			timings_per_token: boolean;
			post_sampling_probs: boolean;
			lora: Array<{ name: string; scale: number }>;
		};
		prompt: string;
		next_token: {
			has_next_token: boolean;
			has_new_line: boolean;
			n_remain: number;
			n_decoded: number;
			stopping_word: string;
		};
	};
	total_slots: number;
	model_path: string;
	role: ServerRole;
	modalities: {
		vision: boolean;
		audio: boolean;
	};
	chat_template: string;
	bos_token: string;
	eos_token: string;
	build_info: string;
	webui_settings?: Record<string, string | number | boolean>;
	/** Workspace routes supported by the server, independent of loaded models. */
	workspace_support?: {
		images: boolean;
		videos: boolean;
	};
	capabilities?: {
		images: boolean;
		videos: boolean;
		lora: boolean;
	};
}

// ── Image Generation Types ───────────────────────────────────────────────────

export interface ImageGenerationRequest {
	/** Krea2 text-to-image only; omitted keeps the current model sampler. */
	sampler?: 'euler' | 'euler_ancestral';
	eta?: number;
	prompt: string;
	model?: string;
	n?: number;
	size?: string;
	response_format?: 'b64_json' | 'url';
	negative_prompt?: string;
	steps?: number;
	cfg_scale?: number;
	seed?: number;
	stream?: boolean;
	preview_interval?: number;
	denoise_tile_size?: number;
	denoise_tile_overlap?: number;
	/**
	 * Merge one LoRA into the model for this request.
	 *
	 * Merge-on-load: the server reloads the model file with the adapter folded
	 * in, so switching or dropping it is a reload. OMITTING THE FIELD IS AN
	 * INSTRUCTION, not a default — it runs the clean model, which is what stops
	 * one styled render from styling every render after it.
	 */
	lora?: LoraSelection;
}

/** `lora: {name, scale}` — the LoRA's installed filename and merge strength. */
export interface LoraSelection {
	/** Installed filename, as listed by GET /v1/diffusion/models?category=lora. */
	name: string;
	/** 0 (identity) .. 2. Defaults to 1.0, the strength it was trained at. */
	scale?: number;
}

export interface ImageEditRequest {
	/**
	 * Reference images, base64, 1..`max_reference_images` of them. The n-ary
	 * form the server prefers; `image` is its one-element alias and the two are
	 * mutually exclusive on the wire, so send exactly one of them.
	 */
	images?: string[];
	/** One-element alias for `images`. Mutually exclusive with it. */
	image?: string;
	mask?: string;
	prompt: string;
	n?: number;
	size?: string;
	response_format?: 'b64_json' | 'url';
	strength?: number;
	negative_prompt?: string;
	steps?: number;
	cfg_scale?: number;
	seed?: number;
	/** Same contract as ImageGenerationRequest.lora. */
	lora?: LoraSelection;
}

export interface ImageGenerationResponseData {
	b64_json?: string;
	url?: string;
	revised_prompt?: string;
}

/**
 * The render RAN and an image came back, and a setting in it did not mean what
 * the caller thought. Distinct from an error, which means nothing rendered.
 * Server-side source of truth: ImageGenerationWarning in
 * tools/server/assets/openapi.json.
 */
export interface ImageGenerationWarning {
	code: string;
	message: string;
}

export interface ImageGenerationResponse {
	id?: string;
	retention?: ImageArtifactRetention;
	artifacts?: ImageArtifact[];
	sampler?: 'euler' | 'euler_ancestral';
	eta?: number;
	seed?: number;
	created: number;
	data: ImageGenerationResponseData[];
	/** Absent when the server had nothing to say about the request. */
	warnings?: ImageGenerationWarning[];
}

export interface ImageGenerationStatus {
	generation_id?: string;
	is_generating: boolean;
	current_step: number;
	total_steps: number;
	progress: number;
	eta_seconds: number;
	model_loaded: boolean;
}

export interface ImageSSEEvent {
	step: number;
	total_steps: number;
	progress: number;
	preview?: string;
}

// ── Video Generation Types ───────────────────────────────────────────────────

export interface VideoGenerationRequest {
	prompt: string;
	model?: string;
	/**
	 * THE CONDITIONING IMAGE FOR IMG2VID, base64, on THIS endpoint.
	 *
	 * P1-1. The UI used to post img2vid to /v1/videos/from-image, which is the
	 * SVD/Wan path: it takes no prompt, whitelists `model` to svd|svd-xt, carries
	 * a motion_bucket_id that means nothing to LTX, and calls the one-argument
	 * encoder -- so an LTX-2.5 render routed there silently lost its audio track,
	 * and on a host with no SVD model it could not run at all. The server has
	 * accepted `image` here since Task 9 (server-video.cpp), where t2v and i2v are
	 * one pipeline with one extra argument and every other field keeps working.
	 */
	image?: string;
	/** Force the prompt enhancer on or off; omitted means the server's default. */
	enhance_prompt?: boolean;
	/**
	 * NULL IS MEANINGFUL AND IS NOT SENT. Null means "the client does not have a
	 * frame count", and the store strips the key rather than serialising it, so
	 * the server applies the loaded model's own recommendation. There is no
	 * client-side default: a count invented here is what core-dumped the server.
	 */
	frames?: number | null;
	fps?: number;
	size?: string;
	response_format?: 'b64_json' | 'url' | 'frames';
	negative_prompt?: string;
	steps?: number;
	cfg_scale?: number;
	seed?: number;
	/**
	 * LTX-2.5 only: pin images at frame positions; the clip is generated
	 * BETWEEN them (~8-frame latent granularity, snapped server-side and
	 * logged). Not combinable with `image` — the form sends one or the other.
	 */
	keyframes?: { image: string; frame: number | 'last' }[];
	/**
	 * CONTINUE THE PREVIOUS RENDER, from the tail latents the server still
	 * holds (a film of shots rather than a cut). Same model, size and fps;
	 * `frames` a positive multiple of the model's temporal compression; and NOT
	 * combinable with `image` or `keyframes`, which the server refuses by name
	 * because frame 0 is already the previous clip's tail. 409 when the server
	 * holds nothing to continue -- see `carry_frames` on
	 * GET /v1/videos/models/status.
	 */
	continue?: boolean;
	/**
	 * LTX-2.5 MSR SUBJECT REFERENCES, base64, 1..5 (the trained ceiling). A
	 * reference says "this character/garment/object looks like this"; it
	 * belongs at NO frame of the clip and is NOT a keyframe with a null
	 * position. They combine freely with `image`, `keyframes` and `continue`.
	 * The server refuses them by name when the resident model carries no MSR
	 * adapter -- gate the control on `references_supported` from the
	 * model-status routes rather than discovering that with a 400.
	 */
	references?: string[];
}

export interface VideoFromImageRequest {
	image: string;
	model?: string;
	/** See VideoGenerationRequest.frames -- null means absent, never a default. */
	frames?: number | null;
	fps?: number;
	response_format?: 'b64_json' | 'url' | 'frames';
	motion_bucket_id?: number;
	steps?: number;
	cfg_scale?: number;
	seed?: number;
}

export interface VideoGenerationResponseData {
	b64_json?: string;
	url?: string;
	frames?: string[];
	fps?: number;
	format?: string;
	model?: string;

	// ── What was actually rendered (P1-4) ─────────────────────────────────────
	//
	// Off the returned video, not off the request. `size` is DISCARDED for a
	// text-only request -- the model renders at a resolution fixed when it was
	// loaded -- and the UI, having nothing else to report, printed back the size
	// it had sent. These fields are what it reports now.
	/** The clip's real "WxH". Present on every response from a current server. */
	size?: string;
	/** The frame count the server actually decoded. */
	frames_rendered?: number;
	/** False when `size` was sent and ignored; `size_note` then explains. */
	size_honored?: boolean;
	requested_size?: string;
	size_note?: string;

	// ── The prompt enhancer (P1-3) ────────────────────────────────────────────
	//
	// A resident Gemma-4 rewrites a short prompt to ~190 words before the text
	// encoder sees it, and the user was never told. `revised_prompt` is what was
	// ACTUALLY generated from.
	revised_prompt?: string;
	prompt_enhanced?: boolean;
	prompt_enhanced_words?: number;
	/**
	 * `disabled` (never asked for) · `unavailable` (asked for, no enhancer
	 * configured) · `ok` · `ok_text_only` (image request; our enhancer is
	 * text-only where the reference's sees the image) · `clamped` (trimmed into
	 * the word band) · `over_band` (accepted but ABOVE the ceiling -- distinct
	 * from clamped on purpose) · `resampled` (a degraded retry) · `too_short` ·
	 * `failed`.
	 */
	prompt_enhancer_status?: string;
	/** Present only on an image request that ran the enhancer; always false. */
	prompt_enhancer_saw_image?: boolean;

	// ── Audio (P1-13) ─────────────────────────────────────────────────────────
	//
	// ABSENT, not empty, when the model produced no soundtrack -- so presence is
	// the test, and the UI must not assume either way.
	audio?: string;
	audio_format?: string;
	audio_sample_rate?: number;
	/** True when the mp4 carries the track; false means play `audio` alongside. */
	audio_in_container?: boolean;
}

export interface VideoGenerationResponse {
	created: number;
	data: VideoGenerationResponseData[];
	/**
	 * What the server had to do to the device before this render could start,
	 * when there was anything to say: it frees the image model's VRAM first,
	 * and says so when it could not. Absent on a render with nothing to report.
	 */
	device_note?: string;
}

export interface VideoGenerationStatus {
	/** The adapter merged into the loaded video model, or null when none is. */
	lora?: string | null;
	/** The scale that adapter was merged at; null when `lora` is null. */
	lora_scale?: number | null;
	/**
	 * Whether the resident model can take MSR subject references. Null on a
	 * server older than the flag: unknown hides the control rather than risking
	 * the generation route's named 400.
	 */
	references_supported?: boolean | null;
	frame_progress_available?: boolean;
	phase?: 'idle' | 'preparing' | 'denoising' | 'finishing';
	is_generating: boolean;
	current_frame: number;
	total_frames: number;
	current_step: number;
	total_steps: number;
	progress: number;
	eta_seconds: number;
	model_loaded: boolean;
	/**
	 * The model the VIDEO context holds, by installed filename, and its path.
	 *
	 * These exist because `model_loaded` alone could not be reconciled with the
	 * diffusion model list: /v1/diffusion/models reports what the IMAGE context
	 * holds, and a video model loaded into the video context appears nowhere in
	 * it. The client needs to know not just that a video model is loaded but
	 * WHICH, or it cannot tell a stale selection from a live one.
	 *
	 * Absent (null) when nothing is loaded, and on servers older than the field.
	 */
	model?: string | null;
	model_path?: string | null;
	/**
	 * The loaded model's frame-count constraint, enumerated server-side by the
	 * same validator that issues the 400. Absent on servers older than this
	 * field; the UI then falls back to a free input with the 400 as backstop.
	 */
	frames?: import('$lib/utils/video-frames').VideoFrameConstraint;
	/**
	 * The resolution this model renders at, fixed when it was loaded (P1-4).
	 *
	 * `size_is_request_controlled` is false for a text-only request, because the
	 * server parses `size`, validates it and then DISCARDS it. A size picker that
	 * offers choices in that state is offering a control that does nothing, and
	 * the result card that then reports the chosen size is asserting a geometry
	 * the artifact does not have. With an image attached the size IS load-bearing
	 * -- the conditioning frame is resized to it -- and a mismatch is a 400.
	 *
	 * Null / absent on servers older than these fields, and when nothing is
	 * loaded; the UI then says it does not know rather than guessing.
	 */
	width?: number | null;
	height?: number | null;
	native_size?: string | null;
	size_is_request_controlled?: boolean;
}

/**
 * GET /v1/videos/models/status -- the MODEL SLOT, not the running render.
 * Deliberately a separate document from VideoGenerationStatus: that one is
 * polled at 1 Hz during a render, this one answers "what is loaded and what can
 * it do next".
 */
export interface VideoModelsStatus {
	object?: string;
	state?: 'unloaded' | 'loading' | 'ready' | 'failed' | string;
	model?: string;
	error?: string | null;
	lora?: string | null;
	lora_scale?: number | null;
	/** Whether a model is resident at all; absent on older servers. */
	model_loaded?: boolean;
	/**
	 * How many pixel frames of the previous render the server can continue from,
	 * 0 when none. Non-zero is the whole precondition for `continue`: a model
	 * reload clears it, and so does a render on a different model.
	 */
	carry_frames?: number;
	/**
	 * Whether the resident model can take MSR subject references at all. Null
	 * on a server older than the flag: there the generation route is still the
	 * authority, so a client treats "unknown" as "do not offer the control",
	 * never as "offer it anyway".
	 */
	references_supported?: boolean | null;
	generating?: boolean;
	width?: number;
	height?: number;
	frames?: import('$lib/utils/video-frames').VideoFrameConstraint;
}

/** Response of POST /v1/videos/models/load. */
export interface VideoModelLoadResponse {
	object: 'video_model';
	model: string;
	model_loaded: boolean;
	model_type: string;
	width: number;
	height: number;
	frames: import('$lib/utils/video-frames').VideoFrameConstraint;
	/** The adapter merged into the loaded model, or null when none is. */
	lora?: string | null;
	/** The scale the adapter was merged at; present only when `lora` is. */
	lora_scale?: number | null;
}

// ── LoRA Adapter Types ───────────────────────────────────────────────────────

export interface LoraAdapter {
	id: number;
	path: string;
	scale: number;
	type?: string;
}

export interface LoraAdapterUpdate {
	id?: number;
	path?: string;
	scale: number;
}

export interface ApiChatCompletionRequest {
	messages: Array<{
		role: ChatRole | 'tool';
		content: string | ApiChatMessageContentPart[];
		/** Present only on the assistant turn that asked for a tool. */
		tool_calls?: ApiChatCompletionToolCall[];
		/** Present only on a tool result, naming the call it answers. */
		tool_call_id?: string;
	}>;
	stream?: boolean;
	model?: string;
	return_progress?: boolean;
	tools?: ApiChatCompletionTool[];
	tool_choice?: 'none' | 'auto' | 'required';
	// Reasoning parameters
	reasoning_format?: string;
	// Generation parameters
	temperature?: number;
	max_tokens?: number;
	// Sampling parameters
	dynatemp_range?: number;
	dynatemp_exponent?: number;
	top_k?: number;
	top_p?: number;
	min_p?: number;
	xtc_probability?: number;
	xtc_threshold?: number;
	typ_p?: number;
	// Penalty parameters
	repeat_last_n?: number;
	repeat_penalty?: number;
	presence_penalty?: number;
	frequency_penalty?: number;
	dry_multiplier?: number;
	dry_base?: number;
	dry_allowed_length?: number;
	dry_penalty_last_n?: number;
	// Sampler configuration
	samplers?: string[];
	backend_sampling?: boolean;
	// Custom parameters (JSON string)
	custom?: Record<string, unknown>;
	timings_per_token?: boolean;
}

export interface ApiChatCompletionToolCallFunctionDelta {
	name?: string;
	arguments?: string;
}

export interface ApiChatCompletionToolCallDelta {
	index?: number;
	id?: string;
	type?: string;
	function?: ApiChatCompletionToolCallFunctionDelta;
}

export interface ApiChatCompletionToolCall extends ApiChatCompletionToolCallDelta {
	function?: ApiChatCompletionToolCallFunctionDelta & { arguments?: string };
}

export interface ApiChatCompletionStreamChunk {
	object?: string;
	model?: string;
	choices: Array<{
		model?: string;
		metadata?: { model?: string };
		delta: {
			content?: string;
			reasoning_content?: string;
			model?: string;
			tool_calls?: ApiChatCompletionToolCallDelta[];
		};
		finish_reason?: string | null;
	}>;
	timings?: {
		prompt_n?: number;
		prompt_ms?: number;
		predicted_n?: number;
		predicted_ms?: number;
		cache_n?: number;
	};
	prompt_progress?: ChatMessagePromptProgress;
}

export interface ApiChatCompletionResponse {
	model?: string;
	choices: Array<{
		model?: string;
		metadata?: { model?: string };
		message: {
			content: string;
			reasoning_content?: string;
			model?: string;
			tool_calls?: ApiChatCompletionToolCall[];
		};
		finish_reason?: string | null;
	}>;
}

export interface ApiSlotData {
	id: number;
	id_task: number;
	n_ctx: number;
	speculative: boolean;
	is_processing: boolean;
	params: {
		n_predict: number;
		seed: number;
		temperature: number;
		dynatemp_range: number;
		dynatemp_exponent: number;
		top_k: number;
		top_p: number;
		min_p: number;
		top_n_sigma: number;
		xtc_probability: number;
		xtc_threshold: number;
		typical_p: number;
		repeat_last_n: number;
		repeat_penalty: number;
		presence_penalty: number;
		frequency_penalty: number;
		dry_multiplier: number;
		dry_base: number;
		dry_allowed_length: number;
		dry_penalty_last_n: number;
		mirostat: number;
		mirostat_tau: number;
		mirostat_eta: number;
		max_tokens: number;
		n_keep: number;
		n_discard: number;
		ignore_eos: boolean;
		stream: boolean;
		n_probs: number;
		min_keep: number;
		chat_format: string;
		reasoning_format: string;
		reasoning_in_content: boolean;
		thinking_forced_open: boolean;
		samplers: string[];
		backend_sampling: boolean;
		'speculative.n_max': number;
		'speculative.n_min': number;
		'speculative.p_min': number;
		timings_per_token: boolean;
		post_sampling_probs: boolean;
		lora: Array<{ name: string; scale: number }>;
	};
	next_token: {
		has_next_token: boolean;
		has_new_line: boolean;
		n_remain: number;
		n_decoded: number;
	};
}

export interface ApiProcessingState {
	status: 'initializing' | 'generating' | 'preparing' | 'idle';
	tokensDecoded: number;
	tokensRemaining: number;
	contextUsed: number;
	contextTotal: number | null;
	outputTokensUsed: number; // Total output tokens (thinking + regular content)
	outputTokensMax: number; // Max output tokens allowed
	temperature: number;
	topP: number;
	speculative: boolean;
	hasNextToken: boolean;
	tokensPerSecond?: number;
	// Progress information from prompt_progress
	progressPercent?: number;
	promptProgress?: ChatMessagePromptProgress;
	promptTokens?: number;
	promptMs?: number;
	cacheTokens?: number;
}

/**
 * Router model metadata - extended from ApiModelDataEntry with additional router-specific fields
 * @deprecated Use ApiModelDataEntry instead - the /models endpoint returns this structure directly
 */
export interface ApiRouterModelMeta {
	/** Model identifier (e.g., "ggml-org/Qwen2.5-Omni-7B-GGUF:latest") */
	name: string;
	/** Path to model file or manifest */
	path: string;
	/** Optional path to multimodal projector */
	path_mmproj?: string;
	/** Whether model is in HuggingFace cache */
	in_cache: boolean;
	/** Port where model instance is running (0 if not loaded) */
	port?: number;
	/** Current status of the model */
	status: ApiModelStatus;
	/** Error message if status is FAILED */
	error?: string;
}

/**
 * Request to load a model
 */
export interface ApiRouterModelsLoadRequest {
	model: string;
}

/**
 * Response from loading a model
 */
export interface ApiRouterModelsLoadResponse {
	success: boolean;
	error?: string;
}

/**
 * Request to check model status
 */
export interface ApiRouterModelsStatusRequest {
	model: string;
}

/**
 * Response with model status
 */
export interface ApiRouterModelsStatusResponse {
	model: string;
	status: ModelStatus;
	port?: number;
	error?: string;
}

/**
 * Response with list of all models from /models endpoint
 * Note: This is the same as ApiModelListResponse - the endpoint returns the same structure
 * regardless of server mode (MODEL or ROUTER)
 */
export interface ApiRouterModelsListResponse {
	object: string;
	data: ApiModelDataEntry[];
}

/**
 * Request to unload a model
 */
export interface ApiRouterModelsUnloadRequest {
	model: string;
}

/**
 * Response from unloading a model
 */
export interface ApiRouterModelsUnloadResponse {
	success: boolean;
	error?: string;
}

// ── HuggingFace Model Browser Types ─────────────────────────────────────────

/** HuggingFace API model search result (from huggingface.co/api/models) */
export interface HFModelSearchResult {
	_id: string;
	id: string;
	author?: string;
	tags: string[];
	downloads: number;
	likes: number;
	pipeline_tag?: string;
	lastModified: string;
	siblings?: { rfilename: string }[];
}

/** Response from POST /v1/models/hf/resolve */
export interface HFResolveResponse {
	repo: string;
	gguf_file: string;
	mmproj_file?: string;
}

/** Response from POST /v1/models/hf/pull */
export interface HFPullResponse {
	status: string;
	model: string;
	repo: string;
	gguf_file: string;
	local_path: string;
	mmproj_file?: string;
	mmproj_local_path?: string;
}

/** Cached model from GET /v1/models/hf/cached */
export interface HFCachedModel {
	id: string;
	user: string;
	model: string;
	tag: string;
	size: number;
	manifest_path: string;
}

/** Download progress from GET /v1/models/hf/downloads */
export interface HFDownloadProgress {
	id: string;
	repo: string;
	file: string;
	status: 'downloading' | 'completed' | 'failed' | 'cancelled';
	progress: number;
	bytes_downloaded: number;
	bytes_total: number;
	local_path?: string;
	error?: string;
}

/** Response from async POST /v1/models/hf/pull */
export interface HFPullAsyncResponse {
	download_id: string;
	status: string;
	repo: string;
	file: string;
}

/** Response from GET /v1/models/hf/downloads */
export interface HFDownloadsResponse {
	downloads: HFDownloadProgress[];
}

// ── Diffusion Model Management Types ────────────────────────────────────────

/** Diffusion model categories */
export type DiffusionModelCategory =
	| 'image'
	| 'video'
	| 'vae'
	| 'lora'
	| 'controlnet'
	| 'ipadapter'
	| 'taesd'
	| 'text_encoder'
	| 'unknown';

/**
 * What a diffusion model architecture can actually be asked to do.
 *
 * Served by /v1/diffusion/models per entry. It is the reason the reference
 * control exists or does not: a single-stream DiT with no img2img branch
 * (Krea-2-Turbo, FLUX.2 Dev, Sana, ...) reports `edit: false`, and offering it
 * a reference image is how the UI used to earn an HTTP 500. Optional, because
 * a server older than that contract sends no `capabilities` at all -- treat an
 * absent block as "unknown", not as "everything is allowed".
 */
export interface DiffusionModelCapabilities {
	txt2img: boolean;
	edit: boolean;
	/** Upper bound on `images[]` for /v1/images/edits; 0 when `edit` is false. */
	max_reference_images: number;
	/**
	 * This architecture's LOAD PATH merges a LoRA adapter into the weights.
	 *
	 * Not "LoRAs exist for this model": most DiT load branches return before the
	 * server's merge hook, so they would accept a `lora` field and silently
	 * ignore it. False means the server refuses the request with a 400 — so the
	 * LoRA control must not be offered at all. Optional for the same reason the
	 * block itself is: a server older than this contract sends nothing, and
	 * absent means "do not offer it", never "allowed".
	 */
	lora?: boolean;
}

/** Information about a diffusion model */
export interface DiffusionModelInfo {
	id: string;
	path: string;
	architecture: string;
	quantization: string;
	size_bytes: number;
	category: DiffusionModelCategory;
	status: 'loaded' | 'unloaded' | 'loading';
	capabilities?: DiffusionModelCapabilities;
	/**
	 * The checkpoint already contains its in-context reference-conditioning
	 * weights.  Pairing it with an identity in-context LoRA would apply that
	 * transform a second time, corrupting both speed and identity fidelity; the
	 * server rejects that combination and model pickers hide the adapter.
	 */
	premerged_in_context?: boolean;
	/** Defaults supplied by the server for this model, not inferred from its filename. */
	generation_defaults?: { steps: number; cfg_scale: number; width?: number; height?: number };
	/** LoRA rows only: the architecture the adapter was trained against. */
	lora_base_arch?: string;
	/** LoRA rows only: the adapter rank. */
	lora_rank?: number;
	/**
	 * LoRA rows only: this adapter fits the CURRENTLY LOADED image model. The
	 * server computes it, because it is the side that knows both architectures;
	 * false whenever nothing is loaded.
	 */
	lora_compatible?: boolean;
	/**
	 * LoRA rows only: this is an IN-CONTEXT (identity-edit / style-reference)
	 * adapter, from `lora.in_context` in its GGUF. These are the adapters that
	 * give Krea-2 reference images at all, so the reference slots appear for a
	 * SELECTED adapter with this flag -- before any request has merged it, which
	 * is the only way the control can exist when the user needs it. The server
	 * still enforces on the loaded model's own `capabilities`.
	 */
	lora_in_context?: boolean;
	/**
	 * LoRA rows only: how this adapter is meant to be driven, in one sentence,
	 * written by the server so the API and this picker cannot tell a user two
	 * different things about the same adapter. In-context adapters name their
	 * measured scale range; style adapters say plainly that none was measured.
	 */
	lora_guidance?: string;
	/**
	 * LoRA rows only, in-context adapters only: the scale below which the
	 * adapter copies the reference verbatim instead of editing it. The slider
	 * clamps to it, so the degenerate case cannot be reached by dragging.
	 * Absent for adapters with no measured floor.
	 */
	lora_min_scale?: number;
}

/** Response from GET /v1/diffusion/models */
export interface DiffusionModelsListResponse {
	data: DiffusionModelInfo[];
	object: 'list';
}

/** Response from GET /v1/diffusion/status */
export interface DiffusionModelsStatusResponse {
	model_loaded: boolean;
	model_path: string;
	is_generating: boolean;
	is_loading?: boolean;
	loading_model?: string;
	load_error?: string;
	/**
	 * The model file itself is resident, but a required component (text encoder,
	 * VAE) is not, so the pipeline cannot generate. Distinct from `model_loaded:
	 * false` with nothing resident, which just means nothing was requested.
	 */
	partially_loaded?: boolean;
}

/** Request to load a diffusion model */
export interface DiffusionModelLoadRequest {
	model: string;
}

/** Request to load a diffusion LoRA adapter */
export interface DiffusionLoraLoadRequest {
	path: string;
	scale?: number;
}

/** Request to load a diffusion ControlNet model */
export interface DiffusionControlnetLoadRequest {
	path: string;
	strength?: number;
}

/** Request to load a diffusion IP-Adapter */
export interface DiffusionIpAdapterLoadRequest {
	path: string;
	scale?: number;
}

// ── Generation History Types ────────────────────────────────────────────────

export interface ImageArtifact {
	index: number;
	url: string;
	mime: 'image/png';
	bytes: number;
}

export interface ImageArtifactRetention {
	status: 'retained' | 'failed' | 'pending';
	error?: string;
}

export interface StoredGeneration {
	/**
	 * PROTECTED FROM "Clear images" / "Clear videos". A pinned generation is
	 * skipped by the bulk clears; deleting it singly still works, because a pin
	 * is protection from a sweep, not a lock.
	 */
	pinned?: boolean;
	/** Free-form labels, searchable alongside the prompt. */
	labels?: string[];
	/** Request name locally; resolved adapter path when server history is available. */
	lora?: { name?: string; path?: string; scale: number };
	retention?: ImageArtifactRetention;
	artifacts?: ImageArtifact[];
	/**
	 * The retained mp4's descriptor, the video side of `artifacts`. Present on a
	 * history row only while the server still holds the file; absent means the
	 * row records a render whose bytes are gone. Validated before it is fetched:
	 * see $lib/services/video-artifacts.
	 */
	artifact?: { url: string; mime: string; bytes: number };
	sampler?: 'euler' | 'euler_ancestral';
	eta?: number;
	id: string;
	type: 'image' | 'video';
	prompt: string;
	negative_prompt: string;
	size: string;
	steps: number;
	cfg_scale: number;
	seed: number;
	created: number;
	images?: string[];
	videoData?: string;
	frameData?: string[];
	thumbnail?: string;
	/**
	 * Video only, and NULLABLE ON PURPOSE. These were absent from the persisted
	 * record, so a rehydrated video could not render the "{frames}f @ {fps}fps"
	 * line the sidebar shows -- which is half of why the sidebar read the
	 * volatile store instead. Null means "the server did not say"; it is never
	 * filled with a guess, because a count the UI invented is exactly the defect
	 * that reached the server as `frames: 16` and core-dumped it.
	 */
	frames?: number | null;
	fps?: number | null;

	/**
	 * What the server ACTUALLY generated from (P1-3), and how it got there.
	 *
	 * Persisted, not just displayed: a 190-word caption a resident Gemma-4 wrote
	 * is the only record of what produced this clip, and losing it on refresh
	 * makes the result unreproducible.
	 */
	revised_prompt?: string;
	prompt_enhanced?: boolean;
	prompt_enhancer_status?: string;
	prompt_enhancer_saw_image?: boolean;
	/** Video only. Whether an `image` conditioned this render. */
	image_conditioned?: boolean;
	/** Video only. Present when the model produced a soundtrack. */
	audio?: string;
	audio_in_container?: boolean;
	/**
	 * Set when a `size` was sent and the server rendered at a different one. The
	 * record then holds BOTH: `size` is what came back, this is what was asked
	 * for. Without it a rehydrated card cannot explain the discrepancy.
	 */
	requested_size?: string;
	/**
	 * True for a row reconstructed from GET /v1/{images,videos}/history rather
	 * than from a generation this browser performed. Server rows carry the
	 * prompt, settings and outcome. Images may also include retained artifact
	 * descriptors; a missing local thumbnail alone does not mean pixels are lost.
	 */
	fromServer?: boolean;
	/** Server-side terminal state: 'completed' | 'failed' | 'pending'. */
	status?: string;
	/** Why a server-side row failed, when it did. */
	error?: string;
	/**
	 * Image only. Tiled denoising changes the render, so seed reuse that did not
	 * carry it was silently incomplete (Phase-5 review finding 12). 0/undefined
	 * means whole-image denoising.
	 */
	denoise_tile_size?: number;
	/**
	 * Which model produced this. Phase 5: the Gallery filters on it and
	 * tweak-and-regenerate needs it to say what the settings belonged to. Server
	 * rows carry it as a column; local rows get it from the generation request.
	 */
	model?: string;
}

/** One row of GET /v1/images/history or GET /v1/videos/history. */
export interface HistoryGeneration {
	retention?: ImageArtifactRetention;
	artifacts?: ImageArtifact[];
	/**
	 * The retained mp4's descriptor, the video side of `artifacts`. Present on a
	 * history row only while the server still holds the file; absent means the
	 * row records a render whose bytes are gone. Validated before it is fetched:
	 * see $lib/services/video-artifacts.
	 */
	artifact?: { url: string; mime: string; bytes: number };
	id: string;
	type: string;
	model: string;
	status: string;
	created_at: number;
	completed_at?: number | null;
	prompt?: string | null;
	negative_prompt?: string | null;
	params?: Record<string, unknown> | null;
	format?: string | null;
	frame_count?: number | null;
	fps?: number | null;
	error?: string | null;
}

export interface HistoryListResponse {
	object: 'list';
	data: HistoryGeneration[];
}
