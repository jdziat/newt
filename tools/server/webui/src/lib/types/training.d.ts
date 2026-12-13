export interface TrainingJobParams {
	model: string;
	data_path?: string;
	data_text?: string;
	epochs: number;
	learning_rate: number;
	optimizer: 'adam' | 'sgd' | 'adamw';
	batch_size: number;
	context_length: number;
	use_lora: boolean;
	lora_rank: number;
	lora_alpha: number;
	validation_split: number;
	weight_decay: number;
	gradient_checkpointing: boolean;
	warmup_steps: number;
	auto_lr: boolean;
	early_stopping_patience: number;
	max_grad_norm: number;
	chunk_tokens?: number;
	ubatch_size?: number;
	flash_attn?: number;
	packing?: boolean;
	stride?: number;
	save_path?: string;
	lr_min?: number;
	lr_decay_epochs?: number;
}

export interface TrainingJob {
	id: string;
	status: 'pending' | 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
	params: TrainingJobParams;
	created_at: number;
	started_at?: number;
	completed_at?: number;
	error?: string;
	metrics?: TrainingMetrics;
	sweep_id?: string;
	queue_position?: number;
	saved_path?: string;
}

export interface TrainingMetrics {
	current_epoch: number;
	total_epochs: number;
	current_batch: number;
	total_batches: number;
	loss: number;
	eval_loss?: number;
	accuracy?: number;
	learning_rate: number;
	tokens_per_second?: number;
	eta_seconds?: number;
	gradient_norm?: number;
	gpu_memory_used?: number;
	gpu_memory_total?: number;
	gpu_utilization?: number;
}

export interface TrainingEvent {
	type:
		| 'batch_done'
		| 'epoch_done'
		| 'eval_done'
		| 'job_done'
		| 'job_failed'
		| 'heartbeat'
		| 'lr_finder'
		| 'early_stopping'
		| 'log'
		| 'gpu_stats';
	job_id: string;
	timestamp: number;
	epoch?: number;
	total_epochs?: number;
	batch?: number;
	total_batches?: number;
	metrics?: TrainingMetrics;
	error?: string;
}

export interface TrainingDataPoint {
	step: number;
	loss: number;
	eval_loss?: number;
	epoch: number;
	timestamp: number;
}

export interface TrainingSweep {
	id: string;
	status: string;
	base_params: Partial<TrainingJobParams>;
	sweep_params: Record<string, number[]>;
	job_ids: string[];
	created_at: number;
	completed_at?: number;
}

export interface TrainingPreset {
	name: string;
	params: Partial<TrainingJobParams>;
	builtin: boolean;
}

export interface TrainingLogEntry {
	message: string;
	level: 'info' | 'warn' | 'error';
	timestamp: number;
}
