import type { ApiModelDataEntry, ApiModelDetails } from '$lib/types/api';

export interface ModelModalities {
	vision: boolean;
	audio: boolean;
}

export interface ModelOption {
	id: string;
	name: string;
	model: string;
	description?: string;
	capabilities: string[];
	modalities?: ModelModalities;
	details?: ApiModelDetails['details'];
	meta?: ApiModelDataEntry['meta'];
	/**
	 * What the server says this artifact IS (P2-7): 'chat' | 'embedding' |
	 * 'projector' | 'diffusion'. Decided from the GGUF's own KV section and the
	 * operator's preset, never from the filename. Undefined on a pre-Phase-5
	 * server, which the picker treats as selectable rather than hidden.
	 */
	kind?: string;
	/** The server's one-clause reason, shown in the "N hidden" disclosure. */
	kind_reason?: string;
}

/**
 * Modality capabilities for file validation
 */
export interface ModalityCapabilities {
	hasVision: boolean;
	hasAudio: boolean;
}
