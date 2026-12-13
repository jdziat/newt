// ── Collections Types ──────────────────────────────────────────────────────────
// Endpoint contract:
//   POST   /v1/collections                         → {collection_id}
//   GET    /v1/collections                         → Collection[]
//   GET    /v1/collections/:id                     → Collection
//   DELETE /v1/collections/:id                     → 204
//   POST   /v1/collections/:id/datasets            (raw JSONL body) → Dataset
//   GET    /v1/collections/:id/datasets            → Dataset[]
//   POST   /v1/collections/:id/train               → 202 {job_id, collection_id, job_kind, status}
//   GET    /v1/collections/:id/jobs/:jid           → CollectionJob
//   GET    /v1/collections/:id/jobs/:jid/events    → SSE (data: CollectionJobEvent, terminal: data: [DONE])
//   POST   /v1/collections/:id/jobs/:jid/cancel    → 202
// Errors: {error:{message, type, code}}

export interface Collection {
	/** Unique collection identifier */
	id: string;
	/** Human-readable collection name */
	name: string;
	/** Base Chronos-2 model for this collection (optional) */
	base_model?: string;
	/** Unix timestamp of creation (seconds) */
	created_at?: number;
}

export interface DatasetStats {
	/** Number of time series in the dataset */
	n_series: number;
	/** Total number of data points across all series */
	n_points: number;
	/** Number of null/missing values */
	n_null: number;
	/** Minimum series length */
	length_min: number;
	/** Maximum series length */
	length_max: number;
	/** Mean series length */
	length_mean: number;
	/** Minimum value across all series (null if no finite values) */
	min: number | null;
	/** Maximum value across all series (null if no finite values) */
	max: number | null;
}

export interface Dataset {
	/** Unique dataset identifier */
	id: string;
	/** Parent collection identifier */
	collection_id: string;
	/** S3 URI of the stored dataset (optional) */
	s3_uri?: string;
	/** Number of time series */
	n_series: number;
	/** Total number of data points */
	n_points: number;
	/** Detailed statistics */
	stats: DatasetStats;
	/** Unix timestamp of creation (seconds) */
	created_at?: number;
}

export interface CollectionTrainRequest {
	/** Context length for Chronos encoder */
	context_length?: number;
	/** Forecast horizon to train for */
	horizon?: number;
	/** Number of training epochs */
	epochs?: number;
	/** Learning rate */
	lr?: number;
	/** Epsilon for Adam optimizer */
	eps?: number;
	/** Weight decay */
	weight_decay?: number;
	/** Maximum gradient norm for clipping */
	max_grad_norm?: number;
	/** Random seed */
	seed?: number;
	/** Enable cross-series learning (multivariate) */
	cross_learning?: boolean;
	/** Restrict training to specific dataset IDs (all datasets if omitted) */
	dataset_ids?: string[];
	/** Fraction of data withheld for evaluation (0–0.5, server default 0.1) */
	holdout_fraction?: number;
}

export type CollectionJobStatus =
	| 'pending'
	| 'queued'
	| 'running'
	| 'completed'
	| 'failed'
	| 'cancelled';

export interface CollectionJob {
	/** Unique job identifier */
	job_id: string;
	/** Parent collection identifier */
	collection_id: string;
	/** Training job kind (always 'chronos' for collections) */
	job_kind: 'chronos';
	/** Current job status */
	status: CollectionJobStatus;
	/** Training progress (present while running) */
	progress?: {
		current_epoch: number;
		total_epochs: number;
		current_window: number;
		total_windows: number;
	};
	/** Latest training metrics */
	metrics?: {
		train_loss: number;
	};
	/** Trained model identifier (set on completion) */
	model_id?: string | null;
	/** S3 URI of the trained model artifact (set on completion) */
	s3_uri?: string | null;
	/** Error message (set on failure) */
	error?: string | null;
	/** Unix timestamp of job creation (seconds) */
	created_at?: number;
	/** Unix timestamp of job completion (seconds, null while running) */
	finished_at?: number | null;
}

export type CollectionJobEvent =
	| { type: 'job_start'; total_epochs: number; total_windows?: number; seq?: number }
	| {
			type: 'epoch';
			epoch: number;
			total_epochs: number;
			mean_loss: number;
			mean_loss_per_label?: number;
			eval_loss?: number;
			total_windows?: number;
			seq?: number;
	  }
	| {
			type: 'batch_done';
			epoch: number;
			window: number;
			total_windows: number;
			loss: number;
			loss_per_label?: number;
			seq?: number;
	  }
	| { type: 'completed'; model_id: string; s3_uri: string; seq?: number }
	| { type: 'cancelled'; seq?: number }
	| { type: 'failed'; error: string; seq?: number };
