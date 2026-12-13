# LTX-2.5 job preparation

The job preparation helper connects persisted video-training assets to the
pinned upstream trainer. The server can manage appearance-training jobs when an
administrator configures the profile below. This does not establish deployment,
model quality, reference/keyframe training or native inference adapter loading.

An administrator supplies a profile with:

```json
{
  "upstream_revision": "a95ab856bf29407b6b066ede0abe1846050db56c",
  "upstream": "/opt/ltx-training/upstream",
  "python": "/opt/ltx-training/venv/bin/python",
  "service_script": "/opt/newt/tools/server/ltx2-service-job.py",
  "worker_manifest": "/opt/ltx-training/worker-manifest.json"
}
```

The worker manifest is produced by `tools/server/ltx2-adapter-contract.py` from
the actual high-precision model components. The execution environment must use
that upstream revision and contain the pinned trainer dependencies. A profile is
trusted administrator configuration, never a client-supplied request field.

Set `LLAMA_LTX2_TRAINING_PROFILE` to the absolute profile filename before
starting the server. Optional `environment` entries in that administrator profile
are passed to preprocessing/training, for example the isolated FFmpeg library
path. The helper scripts must be installed together in the same directory.

The public workflow is:

1. Upload assets and publish a dataset under `/v1/videos/training`.
2. POST `/jobs` with the request below; an optional `idempotency_key` returns the
   same retained job for the same request, including after restart. Reusing a key
   with different settings returns 409.
3. GET `/jobs/:id` or `/jobs/:id/events` for current status and phase. The SSE
   stream sends snapshots and ends with `[DONE]`; reconnecting gets current state
   rather than replaying every historical event.
4. POST `/jobs/:id/cancel` and wait for a terminal status. GET
  `/jobs/:id/checkpoints` to inspect checkpoint names and final verification.

During training, snapshots include `step`, `total_steps` and `progress` (0–1).
These count completed optimizer steps using the pinned upstream metrics hook;
they are not elapsed-time estimates for preprocessing or validation. Regressing
steps and totals that disagree with the job contract fail explicitly. A progress
value of 1 means optimization finished, while `status: complete` additionally
requires successful checkpoint verification. The verification phase is reported
as `verifying_checkpoint`.

Snapshots also include the same step's `loss`, `learning_rate`, and
`step_time_seconds`. An append-only job-local `metrics.jsonl` retains optimizer
metrics even when SSE sampling misses individual steps. Nonfinite or negative
metrics fail the job instead of being reported as valid progress. These are
training measurements, not held-out quality scores.

Preparation errors become failed jobs. Successful HTTP submission is not proof
of training success. A server restart marks interrupted jobs failed instead of
automatically resuming them. The supervisor checks parent liveness during
component hashing and active stages and cancels GPU work when the server dies.
Only one server may manage jobs in a models directory; a controller flock
prevents another server from rewriting live job records during startup.

Prepare a new immutable job directory:

```sh
python tools/server/ltx2-job-plan.py \
  --models-dir /opt/newt/models \
  --job-root /opt/ltx-training/jobs/example \
  --profile /opt/ltx-training/profile.json \
  --request /opt/ltx-training/request.json
```

Example request:

```json
{
  "dataset_id": "pattern-example",
  "steps": 8,
  "rank": 4,
  "width": 384,
  "height": 384,
  "seed": 424242,
  "checkpoint_interval": 2
}
```

Preparation verifies stored asset bytes against SHA-256, checks component
provenance, decodes images, rejects identical decoded pixels across train and
evaluation, and copies normalized images into the job. Captions sharing the same
image receive different filenames so upstream text caches cannot overwrite each
other. The cache identity includes geometry, captions, source hashes, component
hashes, preprocessing options and upstream revision. Caches currently remain
job-local; no shared-cache readiness or locking is implied.

The default recipe is single-frame appearance training. Reference images require
the experimental administrator flag described below. Conditioning frames and
video targets are rejected until their training mapping is implemented.
Evaluation inputs are retained separately and
are never passed to the training preprocessors. Evaluation rendering is still a
separate pending integration.

Once the service has acquired GPU admission, run the prepared plan with the
isolated environment and its required library paths:

```sh
/opt/ltx-training/venv/bin/python tools/server/ltx2-worker.py \
  --plan /opt/ltx-training/jobs/example/plan.json
```

The supervisor verifies component hashes, then executes video encoding, caption
encoding and training sequentially as argv arrays without a shell. Each phase
has its own log. A failed preprocessing stage prevents training. Cancellation
terminates and reaps the active process group. A successful trainer exit still
requires the expected checkpoint, exact tensor coverage/shapes, finite values
and nonzero adapter delta before the job becomes complete.

The plan and its commands are internal artifacts and must not be accepted from
HTTP clients. The server shares admission with image/video generation and Krea
training in that process. A local flock additionally excludes LTX workers using
the same models directory. Neither is a fleet-wide GPU reservation: other router
children and independently launched workers still require coordinated admission.
Full crash-durable publication, fleet-wide leases, checkpoint resume requests,
reference/keyframe modes, evaluation jobs and browser validation remain pending.

The service helper also checks free GPU memory before each preprocessing and
training stage. The administrator profile can select `gpu_device` (default
physical device `0`) and `minimum_free_gpu_mib` (default 44032, the measured
appearance-smoke admission floor). CUDA is bound to the UUID of the measured
device. Insufficient memory fails the job with an explicit admission reason
before launching that stage. This is a capacity check, not a reservation: an
independent production process can still allocate afterward. Larger geometries
and ranks need their own measured admission settings.

## Experimental reference training

For internal qualification, `enable_experimental_reference_training: true` in
the administrator profile allows one to four dataset `reference_ids`. It is off
by default and is not advertised as qualified reference support by the server.
Timestamped conditioning-frame training remains unavailable.

References are verified image assets, snapshotted separately from targets and
excluded from the held-out evaluation pixels. The planner creates one upstream
reference condition per asset. The reference preprocessing wrapper selects
`video_column=reference` and `main_media_column=video`: it encodes reference
pixels but names each cache file after the associated target. Reusing the stock
CLI without that naming distinction collapses targets sharing a reference into
one cache file. The trainer now rejects incomplete paired caches instead of
allowing upstream to silently skip samples. The worker manifest records the
conditioning contract for later inference compatibility checks.

Real CPU VAE preprocessing and upstream input/loss checks have passed for four
pattern targets with one reference: 144 clean reference tokens and 144 target
tokens per sample; reference prediction gradients are zero and target gradients
are nonzero. A real HTTP run subsequently completed target/text/reference
preprocessing and eight transformer optimization steps, verified all 768 adapter
tensors, and passed restart persistence and idempotency. Resuming its step-2 full
state produced an exactly identical step-8 adapter, with metrics retained for
steps 3–8. This is a four-image appearance smoke, not identity-quality, motion,
or native-generation evidence. Keep this mode experimental until those gates pass.
