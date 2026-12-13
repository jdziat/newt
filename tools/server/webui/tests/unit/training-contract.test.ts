import { describe, expect, it } from 'vitest';
import { trainingRequest, trainingJob, trainingEvent } from '$lib/services/training-contract';

describe('text training server contract', () => {
	it('maps sources, renamed fields and explicit zeros/false into the real POST schema', () => {
		expect(
			trainingRequest(
				{
					model: 'old',
					data_path: '/exact/data.jsonl',
					epochs: 3,
					lr_min: 0,
					lr_decay_epochs: 0,
					batch_size: 9,
					use_lora: false,
					gradient_checkpointing: false,
					save_path: '/out.gguf',
					flash_attn: 0
				},
				'selected'
			)
		).toEqual({
			model: 'selected',
			training_file: '/exact/data.jsonl',
			save_path: '/out.gguf',
			hyperparameters: {
				n_epochs: 3,
				learning_rate_min: 0,
				learning_rate_decay_epochs: 0,
				use_lora: false,
				gradient_checkpointing: false,
				flash_attn: 0
			}
		});
		expect(trainingRequest({ data_text: 'exact text\n' }, '')).toEqual({
			model: '',
			training_data: 'exact text\n',
			hyperparameters: {}
		});
	});
	it('normalizes actual backend history into repeatable params and progress', () => {
		const raw = {
			id: 'job',
			status: 'completed',
			created_at: 1,
			finished_at: 2,
			training_data: 'exact text\n',
			save_path: '/out.gguf',
			hyperparameters: {
				n_epochs: 3,
				learning_rate: 0.001,
				learning_rate_min: 0,
				learning_rate_decay_epochs: -1,
				gradient_checkpointing: false,
				flash_attn: -1
			},
			progress: { current_epoch: 2, total_epochs: 3, current_batch: 4, total_batches: 5 },
			metrics: { train_loss: 2.1, tokens_per_sec: 7 }
		};
		const job = trainingJob(raw, 'resident');
		expect(job.completed_at).toBe(2);
		expect(job.params).toEqual({
			model: 'resident',
			data_text: 'exact text\n',
			save_path: '/out.gguf',
			epochs: 3,
			learning_rate: 0.001,
			lr_min: 0,
			lr_decay_epochs: -1,
			gradient_checkpointing: false,
			flash_attn: -1
		});
		expect(job.metrics).toMatchObject({
			loss: 2.1,
			tokens_per_second: 7,
			current_epoch: 2,
			total_epochs: 3,
			current_batch: 4,
			total_batches: 5
		});
		expect(trainingRequest(job.params, 'resident')).toEqual({
			model: 'resident',
			training_data: raw.training_data,
			save_path: raw.save_path,
			hyperparameters: raw.hyperparameters
		});
	});
	it('does not invent data for older jobs that omitted source metadata', () => {
		expect(trainingJob({ id: 'old', hyperparameters: { n_epochs: 1 } }, '').params).toEqual({
			model: '',
			epochs: 1
		});
	});
	it('maps backend terminal events and metrics to store events with stream job identity', () => {
		expect(
			trainingEvent({ type: 'completed', created_at: 10, metrics: { train_loss: 1 } }, 'job')
		).toMatchObject({ type: 'job_done', timestamp: 10, job_id: 'job', metrics: { loss: 1 } });
		expect(
			trainingEvent({ type: 'failed', created_at: 11, message: 'bad data' }, 'job')
		).toMatchObject({ type: 'job_failed', error: 'bad data', job_id: 'job' });
		expect(
			trainingEvent(
				{
					type: 'batch_done',
					created_at: 12,
					epoch: 1,
					total_epochs: 2,
					batch: 3,
					total_batches: 4,
					metrics: { train_loss: 2, tokens_per_sec: 8 }
				},
				'job'
			)
		).toMatchObject({
			type: 'batch_done',
			metrics: {
				current_epoch: 1,
				total_epochs: 2,
				current_batch: 3,
				total_batches: 4,
				loss: 2,
				tokens_per_second: 8
			}
		});
	});
});
