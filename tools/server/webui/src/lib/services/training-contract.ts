import type {
	TrainingJob,
	TrainingJobParams,
	TrainingEvent,
	TrainingMetrics
} from '$lib/types/training';

type WireObject = Record<string, any>;

/** The server uses OpenAI-style training sources and nested hyperparameters. */
export function trainingRequest(params: Partial<TrainingJobParams>, model: string) {
	const {
		data_path,
		data_text,
		epochs,
		lr_min,
		lr_decay_epochs,
		save_path,
		batch_size: _unsupportedBatchSize,
		model: _model,
		...hyperparameters
	} = params;
	return {
		model,
		...(data_path !== undefined
			? { training_file: data_path }
			: data_text !== undefined
				? { training_data: data_text }
				: {}),
		...(save_path !== undefined ? { save_path } : {}),
		hyperparameters: {
			...hyperparameters,
			...(epochs !== undefined ? { n_epochs: epochs } : {}),
			...(lr_min !== undefined ? { learning_rate_min: lr_min } : {}),
			...(lr_decay_epochs !== undefined ? { learning_rate_decay_epochs: lr_decay_epochs } : {})
		}
	};
}

function metrics(raw: WireObject, progress: WireObject = {}): TrainingMetrics {
	return {
		...raw,
		loss: raw.train_loss ?? raw.loss ?? 0,
		tokens_per_second: raw.tokens_per_sec ?? raw.tokens_per_second ?? 0,
		current_epoch: progress.current_epoch ?? progress.epoch ?? raw.current_epoch ?? 0,
		total_epochs: progress.total_epochs ?? raw.total_epochs ?? 0,
		current_batch: progress.current_batch ?? progress.batch ?? raw.current_batch ?? 0,
		total_batches: progress.total_batches ?? raw.total_batches ?? 0,
		learning_rate: raw.learning_rate ?? 0,
		eta_seconds: raw.eta_seconds ?? 0
	};
}

export function trainingJob(raw: WireObject, model = ''): TrainingJob {
	const hp = raw.hyperparameters ?? {};
	const { n_epochs, learning_rate_min, learning_rate_decay_epochs, ...rest } = hp;
	const params = raw.params ?? {
		model: raw.model ?? model,
		...rest,
		...(n_epochs !== undefined ? { epochs: n_epochs } : {}),
		...(learning_rate_min !== undefined ? { lr_min: learning_rate_min } : {}),
		...(learning_rate_decay_epochs !== undefined
			? { lr_decay_epochs: learning_rate_decay_epochs }
			: {}),
		...(raw.training_file !== undefined
			? { data_path: raw.training_file }
			: raw.training_data !== undefined
				? { data_text: raw.training_data }
				: {}),
		...(raw.save_path !== undefined ? { save_path: raw.save_path } : {})
	};
	return {
		...raw,
		params,
		completed_at: raw.finished_at ?? raw.completed_at,
		...(raw.metrics ? { metrics: metrics(raw.metrics, raw.progress) } : {})
	} as TrainingJob;
}

export function trainingEvent(raw: WireObject, jobId: string): TrainingEvent {
	return {
		...raw,
		job_id: raw.job_id ?? jobId,
		timestamp: raw.created_at ?? raw.timestamp,
		type: raw.type === 'completed' ? 'job_done' : raw.type === 'failed' ? 'job_failed' : raw.type,
		...(raw.metrics ? { metrics: metrics(raw.metrics, raw) } : {}),
		...(raw.type === 'failed' ? { error: raw.error ?? raw.message } : {})
	} as TrainingEvent;
}
