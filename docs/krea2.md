# Krea-2 image generation API

Newt serves the Krea-2 image DiT in two checkpoints, with optional LoRA
adapters and, through a community in-context adapter, 1 to 4 reference images.
This page is the API guide. The served OpenAPI at `GET /openapi.json` (Swagger at
`/docs`) is the authoritative field-level spec; numbers here were measured on the
CUDA host (RTX PRO 6000 Blackwell, GPU VAE) on 2026-09-06 unless stated.

## Models

| registry id | checkpoint | steps | `cfg_scale` | notes |
|---|---|---|---|---|
| `krea2-turbo-q8_0.gguf` | Krea-2 Turbo (distilled) | 8 | 1.0 (guidance disabled) | 1.2 s warm at 512², 5 s at 1024² |
| `krea2-base-q8_0.gguf` | Krea-2 Base (non-distilled) | 28 | 5.5 | real classifier-free guidance, two DiT forwards per step; 23 s at 512², 100 s at 1024² |

Both share the same architecture, the same Qwen-Image 16-channel VAE and the
same Qwen3-VL-4B prompt encoder, so one LoRA GGUF applies to either. Defaults
apply when `steps` or `cfg_scale` are `0`. Base's `cfg_scale` follows the
server-wide convention `cond + g·(cond − uncond)`; the reference pipeline's
`guidance_scale 4.5` is `5.5` in that convention, so do not copy the reference
number literally. Base also uses a dynamic time shift derived from the output
size, tuned for 512² to 1280²; larger outputs extrapolate.

### Alternate Qwen encoder (experimental)

Krea-2 conditioning is tied to the Qwen3-VL-4B encoder: Newt's refiner
expects twelve captures in the fixed layer order
`[1,4,7,10,13,16,19,22,25,28,31,34]`, each 2560-wide, with the Qwen chat
template and vocabulary. A modified Qwen checkpoint can be tested by setting
`LLAMA_KREA2_TEXT_ENCODER` to its converted GGUF path before starting the
server. The loader logs the exact override path. Regenerate `taps` caches when
the encoder changes and keep baseline and replacement results separate. The
default bundled Qwen encoder is unchanged.

Default output is 1024×1024. Use widths and heights that are multiples of 16: the VAE works on 8-pixel blocks and the DiT patches those 2×2, so other sizes are floored, and the reference path refuses an odd latent grid.

`GET /v1/diffusion/models` lists both with `"capabilities"`:

```json
{"txt2img": true, "edit": false, "max_reference_images": 0, "lora": true}
```

`edit` and `max_reference_images` flip to `true` / `4` on the loaded row only
while an in-context adapter is merged (see References).

## Text to image

`POST /v1/images/generations` is unchanged for Krea-2 apart from the `lora`
field below.

```sh
curl http://localhost:8080/v1/images/generations -H 'Content-Type: application/json' -d '{
  "model": "krea2-turbo-q8_0.gguf",
  "prompt": "a photorealistic red apple on a wooden table",
  "width": 1024, "height": 1024,
  "seed": 42,
  "response_format": "b64_json"
}'
```

For Base, `negative_prompt` is honoured (empty string when omitted, matching the
reference pipeline). Sending `cfg_scale: 1.0` to Base runs a single forward per
step (about 3× faster, no guidance).

## LoRA adapters

Adapters are LoRA GGUFs produced by `scripts/convert-lora.py --arch krea2` from
the PEFT safetensors that Krea publishes (`krea/Krea-2-LoRA-*`) or from
community adapters in ComfyUI naming. The registry lists them under
`GET /v1/diffusion/models?category=lora`:

```json
{
  "id": "krea2-lora-retroanime.gguf",
  "category": "lora",
  "lora_base_arch": "krea2",
  "lora_in_context": false,
  "lora_compatible": true,
  "status": "unloaded"
}
```

`lora_compatible` is true when the adapter's base architecture matches the
loaded image model. `lora_in_context` marks adapters that take reference
images.

Select one per request on either image endpoint:

```json
"lora": {"name": "krea2-lora-retroanime.gguf", "scale": 1.0}
```

`loras: [ ... ]` is accepted as an alias with exactly one element. Rules:

- Merge-on-load is the only mechanism. The adapter is merged into the model
  weights when the model loads. A request naming a different adapter, a
  different scale, or no adapter at all reloads the model, so a merged adapter
  never leaks into a later request.
- Repeat requests with the same `(model, lora, scale)` do not reload.
- Unknown id, base-architecture mismatch, or a model whose `capabilities.lora`
  is false is a `400` naming the id. A failed merge keeps the previously loaded
  model resident and returns an error.
- `POST /v1/diffusion/lora/load` `{"name": ..., "scale": ...}` merges the same
  way. The merge is not sticky: the next image request without a matching
  `lora` field drops it. `POST /v1/diffusion/lora/unload` reloads the clean model.

Cost: a merge dequantizes, merges and requantizes every targeted tensor, which
takes 48 to 68 s on the CUDA host against 3 s for a clean reload. Switching
adapters per request is therefore a roughly one-minute operation.

Eleven adapters ship as bundles: the nine official style adapters
(`krea2-lora-retroanime`, `-sunsetblur`, `-kidsdrawing`, `-darkbrush`,
`-vintagetarot`, `-dotmatrix`, `-rainywindow`, `-neondrip`, `-softwatercolor`)
and the two in-context adapters below.

## Reference images

No official Krea-2 checkpoint takes an image. References go through the
community in-context adapter `conradlocke/krea2-identity-edit`, shipped as
`krea2-identity-edit-r64.gguf` (457 MB) and `krea2-identity-edit-r128.gguf`
(914 MB), both with `lora_in_context: true`. The prompt encoder also needs the
Qwen3-VL vision tower (`mmproj-F16.gguf`), which the Krea-2 bundles now include.

Use `POST /v1/images/edits`:

```sh
curl http://localhost:8080/v1/images/edits -H 'Content-Type: application/json' -d '{
  "model": "krea2-turbo-q8_0.gguf",
  "prompt": "the same person wearing a red hat, standing in the neon alley",
  "images": ["<base64 scene>", "<base64 person>"],
  "lora": {"name": "krea2-identity-edit-r64.gguf", "scale": 1.0},
  "grounding_px": 768,
  "size": "1024x1024",
  "seed": 102,
  "response_format": "b64_json"
}'
```

| field | meaning |
|---|---|
| `images` | 1 to 4 base64 PNG/JPEG references, in order. `image` is the one-element alias. The adapter was trained with at most 2; 3 and 4 work but are outside its training distribution. Order is preserved: the workflow convention is scene first, subject last. |
| `lora` | Required, and must be an in-context adapter. |
| `grounding_px` | Longest side each reference is downscaled to before the prompt encoder sees it. Default 768, allowed 256 to 1024, trained 384 to 768. Encoder cost grows quadratically: 576 rows per reference at 768, 1024 at 1024, against a 4096-row context. |
| `size` | Output geometry. References are fitted to it (scaled, centre-cropped to the grid); unlike FLUX.2 Klein, the output size never follows the reference. |
| `mask` | Not supported on Krea-2 (no inpainting path). |
| `ref_boost` | Not implemented. Always refused so a client copying the community workflow's `4.0` is told rather than silently served at 1.0. |

How it works: the references are VAE-encoded and placed as clean (never noised)
tokens between the text and the target in the DiT's single stream, each on its
own frame with centred positional offsets, and the same downscaled images are
shown to the Qwen3-VL prompt encoder so the text conditioning is grounded in
them. Only the target slice is decoded. On Base, the unconditional branch
carries the same references with an empty prompt.

Every refusal is a `400` with a message naming the fix, decided before any
model reload where possible:

| condition | code |
|---|---|
| no `lora` on a Krea-2 edit | `unsupported_operation` |
| `lora` is not an in-context adapter | `unsupported_operation` |
| more than 4 references | plain 400 naming both counts |
| `grounding_px` outside 256 to 1024, or sent to a non-Krea-2 model | plain 400 / `unsupported_operation` |
| `ref_boost` present | `unsupported_operation` |
| `mask` present | `unsupported_operation` |
| grounded prompt exceeds the encoder context | plain 400 naming the row counts |
| merged model still reports no reference support | `unsupported_operation`, naming the missing term (adapter flag, vision tower, or DiT) |

The text-embedding cache is keyed on the prompt, the negative prompt, the
reference images' content, `grounding_px`, and whether guidance is on, so a
repeat with different references never reuses stale conditioning.

Measured (Turbo, 1024², warm, adapter already merged):

| references | wall |
|---|---|
| 1 | 4.1 s |
| 2 | 7.2 s |
| 3 | 10.6 s |

Cold, the first request pays the 64 s merge. Base with references at 20 steps
and `cfg_scale 3.0` takes 20 s for one reference and 37 s for two; identity
preservation there is visibly weaker, because the adapter was trained against
the gated Krea-2 Raw checkpoint and Base stands in for it. VRAM peak with
references was 27 GB against the bundle's declared 35 GB.

## Training a LoRA

Krea-2 can train its own LoRA adapters from a handful of image/caption pairs.
Training runs in-process against a resident Krea-2 model and produces a
standard LoRA GGUF, loadable the same way as the shipped adapters
(`lora: {name, scale}`). There is no separate training server or CLI: the
whole flow is available through HTTP and the Image LoRA workspace at
`/#/training/images`.

### Corrected VAE targets (2026-09-11)

Use a build containing the Wan/Qwen encoder correction before training new
adapters. Older Newt builds applied the decoder-only `post_quant_conv`
while encoding each image, then applied it again during decoding. The cached
training targets contained a pronounced lattice. On a reference validation crop, removing this operation improved
reconstruction PSNR from 10.90 to 41.92 dB.

Corrected preprocessing responses, `plan.json`, and effective job configs record
`latent_encoding: "qwen-vae-mean-v2"`; saved adapters record
`lora.latent_encoding = "qwen-vae-mean-v2"`. Model weight hashes alone cannot
detect this software-dependent change. The training worker rejects plans with a
missing or unknown encoding marker.

To recover an older training run, start a new job from the original uploaded
images and captions using the corrected build. New API jobs preprocess fresh
latents automatically. Do not reuse old latent caches or relabel old adapters;
the adapters must be retrained. Preserve old checkpoints if needed for comparison.

The older measurements below describe historical runs made before this fix.
Their rendered quality and suggested strength settings require reevaluation with
corrected training targets. A clean VAE reconstruction establishes target
correctness for the tested image; validate the resulting adapter with held-out
identity, pose and spatial-composition renders before treating training as successful.

### The flow

1. Create a batch (`POST /v1/diffusion/training/batches`).
2. Append items to it, repeatedly (`POST .../batches/{id}/items`) — this
   endpoint is deliberately built for many small calls rather than one big
   upload; see the caps below.
3. Optionally preprocess only (`POST /v1/diffusion/training/jobs` with
   `"dry_run": true`) to check that every caption/image encodes cleanly
   before spending training time on it.
4. Start a real job (`POST /v1/diffusion/training/jobs` without `dry_run`).
5. Poll `GET .../jobs/{id}` or stream `GET .../jobs/{id}/events` (SSE) for
   progress.
6. The finished adapter lands at `<models_dir>/gen/loras/<output_name>.gguf`
   and is registered immediately — no rescan needed — so it shows up in
   `GET /v1/diffusion/models?category=lora` and can be selected with
   `lora: {"name": "<output_name>.gguf", "scale": 1.0}` on either image
   endpoint, exactly like a bundled adapter.

A Krea-2 model must already be resident with no LoRA merged into it, because
preprocessing runs on the resident pipeline's VAE and text encoder. Whether the
job may train a *different* checkpoint depends on `cache_mode`:

- **`cache_mode: "fused"` (the default).** The resident model is the default
  `base_model` **and the only legal one**: if `base_model` names a different
  checkpoint the job is refused with `400` naming both files. Conditioning is
  built by the resident checkpoint — the cache holds the *fused* text, and
  fusion runs through the DiT's per-checkpoint `txtfusion` weights, which
  differ between Base and Turbo — so you must train against the checkpoint you
  will render with. `encode_model` / `encode_model_sha256` in the plan name the
  resident checkpoint.
- **`cache_mode: "taps"`.** The cache holds the *pre-fusion* 12-layer encoder
  capture instead, and fusion moves inside the training graph, where it runs
  with the trained checkpoint's own weights. Taps come from the Qwen3-VL text
  encoder rather than from the DiT, so the cache carries none of the
  per-checkpoint `txtfusion` divergence that pins a fused cache to one
  checkpoint, and `base_model` may name any checkpoint — Base-resident while
  training Turbo, or the other way round. `encode_model` /
  `encode_model_sha256` then name the **text encoder** GGUF, not the
  checkpoint, because the checkpoint contributed nothing to those rows.

  One honest caveat about *which* encoder file that is: the encoder is
  discovered inside the **resident bundle's own directory**, and the candidate
  list spans quantizations, so training Turbo while Base is resident caches
  taps from the *Base bundle's* encoder file — the same Qwen3-VL-4B model, but
  possibly a different build or quantization from the one the Turbo bundle
  ships. The recorded hash is that resident file, which is exactly why it is
  recorded. The difference is orders of magnitude smaller than the `txtfusion`
  divergence this relaxation is about, so the relaxation stands; for the
  closest match, render a taps-trained adapter under a bundle carrying the same
  encoder build the plan names.

  This mode is what **`"scope": "full"`** requires (below): the text-fusion
  layers can only receive a gradient when the refiner is inside the graph.

Reload the model clean first with `POST /v1/diffusion/lora/unload` if a merge
is active.

**While a job is running (including a dry run), `/v1/images/generations`,
`/v1/images/edits`, `/v1/videos/generations`, `/v1/videos/from-image`,
`POST /v1/videos/models/load` and `POST /v1/diffusion/models/load`
refuse with `503` and `code: "training_in_progress"`**, naming the job id — a training job may be using the exact model file those
endpoints would render with, and a video model *load* pulls multiple GB into
the VRAM the job's memory gate measured as free. That is the complete list of
gated endpoints; every other route answers normally. `POST /v1/diffusion/models/load`
is check-only, though, not claim-then-check like the video routes below: there
is no image-side activity latch to claim, so the window between the check and
the handler's own allocation stays open. That is a known, deliberate gap, not
parity with the video fix. Only one job runs at a
time server-wide; a
second `POST .../jobs` while one is active is refused with `409` naming the
running job's id and the endpoint to cancel it.

**The interlock runs both ways.** A video render or a video model load owns the
GPU just as a training job does, so `POST /v1/diffusion/training/jobs` (real or
`dry_run`) refuses with `409` and `code: "video_in_progress"` while one is in
flight, naming it — `the GPU is held by a video render on 'ltx2.gguf'` — and
pointing at `GET /v1/videos/status` and `POST /v1/videos/cancel`. A video model
that is merely *resident and idle* is not a conflict and does not refuse
anything: nothing is running, and refusing there would refuse training on every
host that has ever loaded a video model.

The claim is taken at the **top** of every video route that allocates, before
the request body is even parsed, and the training latch is read only after it —
never the reverse. Reading first and claiming later leaves an interval in which
both sides see a clear latch and both proceed; that interval is what closes the
interlock's last hole, and it covers the *implicit* model load inside
`/v1/videos/generations` as well as the explicit one. `GET /v1/videos/status`
reports `device_busy` and `device_busy_with` so the string a training refusal
names can actually be seen at the endpoint the refusal points to
(`is_generating` is unchanged and still means strictly "a render loop is
running").

### Worked example

```sh
# 1. Create a batch
curl -s http://localhost:8080/v1/diffusion/training/batches \
  -H 'Content-Type: application/json' -d '{
    "name": "retro-anime-style",
    "defaults": {"resolution": 512, "caption_dropout": 0.1}
  }'
# {"id": "batch_i3Q0LhU6VxPyw8GoUvLjC8C0xifJ92hq"}

# 2. Append items (repeat this call as many times as needed)
curl -s http://localhost:8080/v1/diffusion/training/batches/batch_.../items \
  -H 'Content-Type: application/json' -d '{
    "items": [
      {"image": "<base64 or data:...;base64,...>", "caption": "a red apple on a table"}
    ]
  }'
# {"count": 1, "warnings": []}

# 3. Start the job
curl -s http://localhost:8080/v1/diffusion/training/jobs \
  -H 'Content-Type: application/json' -d '{
    "batch": "batch_...",
    "output_name": "retro-anime-style",
    "steps": 1000,
    "rank": 32,
    "resolution": 512
  }'
# {"id": "job_...", "status": "pending"}

# 4. Poll, or stream events
curl -s http://localhost:8080/v1/diffusion/training/jobs/job_...
curl -N http://localhost:8080/v1/diffusion/training/jobs/job_.../events

# 5. Use the result once "status": "completed"
curl http://localhost:8080/v1/images/generations -d '{
  "model": "krea2-turbo-q8_0.gguf",
  "prompt": "a photorealistic red apple on a wooden table",
  "lora": {"name": "retro-anime-style.gguf", "scale": 1.0}
}'
```

### Batches

`POST /v1/diffusion/training/batches` takes `name` (required) and optional
`defaults: {resolution, caption_dropout}` (512, 0.1), validated with exactly
the rules the job path enforces (`resolution` a multiple of 16 in 64–2048,
`caption_dropout` in [0, 1)) — a `400` here rather than a surprise later.
These are the fallbacks `POST .../jobs` uses when the request omits
`resolution` / `caption_dropout`, on both the dry-run and the real path. It
returns `{"id": "batch_<32 chars>"}`.

`POST .../batches/{id}/items` appends `items: [{image, caption, references}]`
and is all-or-nothing per call: nothing is written to disk unless every item
in the array validates. Repeated calls accumulate — the response's `count` is
the batch's total after the append, not the delta.

Per-request caps exist because an append call decodes every image before
writing anything, so an unbounded request is an unbounded allocation:

| cap | limit | refusal |
|---|---|---|
| items per call | 64 | `at most 64 items are allowed per request (got N); call this endpoint again to append the rest` |
| cumulative decoded bytes per call | 96 MiB (roughly three max-size images) | `<item N[ reference K]>: cumulative decoded image size for this request exceeds 96 MB; split remaining items into another call` |
| decoded size, per image | 32 MB | `item N: image exceeds the 32 MB decoded-size limit` |
| references per item | 4 | `item N: at most 4 references are allowed (got K)` |
| batch size | 10,000 items | `batch would exceed the 10000-item limit` |

An item's `references` are decoded, validated and stored, but the **v1
trainer ignores them**: it trains on the item's own latent and caption only.
They are accepted so a batch built today survives a later reference-aware
trainer; supplying them changes nothing about the adapter produced now.

Well-behaved callers (small per-item images, a handful of items per call)
never hit these — the endpoint is designed to be called many times rather
than once with everything.

Other item-level refusals, all `400` naming the item index: `image`
missing, undecodable base64, undecodable image data, short side below 256
px, `caption` missing/empty. A caption over 2000 characters is not
rejected — it comes back as a **warning** in the response's `warnings`
array and the item is still appended. That 2000-character figure is a
character-count heuristic, not a token count against the encoder's actual
budget (the batch store has no loaded-model handle to tokenize against).

`GET .../batches/{id}` returns the batch detail including a `dimensions`
histogram (distinct width/height pairs, a sizing hint) and the `jobs`
currently referencing it. `GET .../batches` lists summaries,
newest-created first. `DELETE .../batches/{id}` refuses with `400` naming
the job ids while any job is using the batch (`batch is in use by job(s):
...`); both `GET` and `DELETE` answer `404` (`batch not found`) for an
unknown id.

### Preprocessing (what a job's first phase does)

Before any training step, a job (or a `dry_run`) fits each image into a
centred square crop at the training resolution, VAE-encodes it, and
separately runs each caption through the same text encoding path image
generation uses — so the training cache and inference conditioning cannot
drift apart. In the default `fused` mode that path is run to completion,
through the DiT's text-fusion refiner, which is why `base_model` must then be
the resident checkpoint: the fused text is produced by *this* checkpoint's
`txtfusion` weights, and no other checkpoint's conditioning would match it.
Every caption is padded to the longest row count seen in the batch
(`max_text_rows`), since the trainer trains one fixed-shape graph per job.

The cache files, under `<models_dir>/training/jobs/<job id>/`:

| file | `fused` | `taps` |
| --- | --- | --- |
| `latents/<i>.bin` | F32 `16 * (res/8)^2`, `[W, H, C]` W fastest | same |
| text stream | `text/<i>.bin`, F32 `2560 * rows` | `text/<i>.taps`, F32 `12 * 2560 * rows` |
| `text/<i>.rows` | decimal row count, one line | same |
| key-padding mask | — (fusion already applied it) | `text/<i>.mask`, F32 one per row |
| empty prompt | `text/empty.bin` + `.rows` | `text/empty.taps` + `.rows` + `text/empty.mask` |

In both cases the row dimension is the slowest: a text row is `text_dim`
contiguous floats, where `text_dim` is `2560` (the refiner width) in `fused`
mode and `12 * 2560 = 30720` (the stacked tap width) in `taps` mode. `plan.json`
records `cache_mode`, and in `taps` mode also `text_taps` (12) and
`text_tap_dim` (2560). The mask is all-ones today — the interior-PAD prompt
layout is refused in both modes — and is written so a consumer reads it rather
than assuming its shape.

Two preprocessing refusals apply to both a dry run and a real job, before
anything is written to disk:

- **A LoRA is merged into the resident model.** `400`:
  `the resident model has the LoRA '<name>' merged into its weights, so the
  base model's sha256 would not describe what would be trained. Reload the
  model without a LoRA (POST /v1/diffusion/lora/unload) and preprocess
  again.`
- **`LLAMA_KREA2_PAD=1` is set on the server process.** That
  environment variable selects an interior-padded prompt layout
  (`[prefix | prompt | PAD… | suffix]`); the trainer's per-item text mask
  can only mask a trailing run, so it cannot represent an interior pad and
  training against that layout would be silently mis-conditioned. `400`:
  `LLAMA_KREA2_PAD is set, which selects the padded [prefix | prompt |
  PAD... | suffix] prompt layout; training caches cannot use it because the
  trainer's text mask is a suffix mask and cannot mask the interior PAD
  rows. Unset LLAMA_KREA2_PAD and preprocess again.` This does not
  affect ordinary generation — only training preprocessing refuses.

Preprocessing runs under the same lock that protects the resident model, so
a dry run against a large batch briefly behaves like any other request that
holds the model (see the 503 rule above — a dry run also claims the
one-job-at-a-time slot, so it is reported as a named job rather than looking
hung).

### Starting a real job

`POST /v1/diffusion/training/jobs` without `dry_run` validates the whole
body up front — an unknown field name is a `400` naming it, the same
policy `/v1/images/generations` uses for stray fields — then checks the
batch exists and is non-empty, then that the estimated training working set
fits in free device memory:

`the training working set at resolution R (rank K, up to 546 text rows)
plus the X GiB base model is estimated at Y GiB, but only Z GiB is free on
<device>; lower 'resolution' or 'rank'`

546 rows is a deliberately pessimistic upper bound (the padded text
geometry is only known after preprocessing has encoded every caption, and
this gate must answer before that), so this refuses more often than the
real run would need — it never under-refuses.

Key fields (defaults in parentheses): `output_name` (required — becomes
`<output_name>.gguf`; letters, digits, `.`, `_`, `-` only, no leading dot),
`rank` (32, 1–128), `alpha` (defaults to rank), `learning_rate` (1e-4, in
(0, 1]), one of `steps` or `epochs` (required; `steps` wins if both given),
`batch_size` (4, 1–64 — this is gradient accumulation, not a batched
forward), `resolution` (the batch's `defaults.resolution`, a multiple of 16 in
64–2048), `caption_dropout` (the batch's `defaults.caption_dropout`, in
[0, 1)), `seed` (42), `warmup_steps` (see below), `checkpoint_every_epochs` (derived from the run length,
about ten checkpoints; 0 disables intermediate checkpoints), `checkpoint_keep`
(3; the newest N epoch checkpoints stay on disk and older ones are deleted and
deregistered as they are superseded — 0 keeps every one, and the final adapter
is never pruned), `scope` (`"official"`, `"full"` or `"attention"` — see below), `force_cpu`
(loads the trainer's DiT on the CPU backend).

A field of the wrong JSON type (`"rank": "32"`) is a `400` naming the field —
it is not silently replaced by the default. An unknown field is a `400` too.

#### `warmup_steps`, and why the default is not zero

`warmup_steps` is the length of the linear learning-rate warmup, in optimizer
steps. The rate rises from `learning_rate / warmup_steps` on the first step to
`learning_rate` on step `warmup_steps`, then holds. `0` disables warmup and
holds `learning_rate` from the first step, which is what musubi-tuner's Krea-2
recipe specifies. It may not exceed the job's step count.

**Omitted, it is `max(1, steps / 10)`, not `0`.** That is the value this
endpoint has always used, kept so an existing caller's job is unchanged by the
field appearing — but it is not the library default (`0`, at
`src/llama-diffusion-train.cpp:359`) and it is not the reference recipe.
Two consequences worth knowing before you compare runs:

- A job you believed was running the reference recipe was running a warmup.
- **The default scales with the step count**, so two jobs that differ only in
  length also differ in learning-rate trajectory: 525 steps warms over 52,
  3136 steps over 313. Any comparison across step budgets is confounded unless
  `warmup_steps` is set explicitly on every arm.

The resolved value is echoed as `config.warmup_steps` on jobs created from
this build onward. **Records written before the field existed are not
backfilled**: an older job's config has no `warmup_steps`, and the value it
ran was `max(1, steps / 10)`.

#### `config.effective`

Alongside the request fields, a job's `config` carries a response-only
`effective` block: `warmup_steps`, `beta1`, `beta2`, `eps`, `weight_decay`,
`max_grad_norm`, `grad_type_policy` and `build` (the server build that ran it).

`effective` itself is never accepted in a request. `warmup_steps` is mirrored
there from the top-level request field of the same name; the rest have no
request field at all.

**`build` is the build's label, and a build can be told to lie about it.**
`LLAMA_BUILD_COMMIT` and `LLAMA_BUILD_NUMBER` are honoured from the
CMake cache if they were ever passed with `-D` (`CMakeLists.txt:132`), and a
cached value wins over the computed one on every later re-configure. A build
directory configured months ago with an explicit `-DLLAMA_BUILD_COMMIT`
therefore reports that commit forever, and a plain re-configure does not clear
it. Measured on one such directory: git said `b3c6982ba`, the binary said
`b97-cd15ad678`, a re-configure changed nothing, and only unsetting the cache
entries restored agreement. From the repo root:

```bash
cmake -S . -B build -U LLAMA_BUILD_COMMIT -U LLAMA_BUILD_NUMBER
cmake --build build --target llama-server
```

Both steps are needed. Unsetting the cache regenerates `build-info.cpp`; it
does not touch a binary that is already built, so a server started before the
rebuild still reports the old label.

So an implausible `build` (a commit you do not recognise, or a build number far
below `git rev-list --count HEAD`) means check `CMakeCache.txt`, not that the
job lied.

**The build label is a convenience, not provenance.** To bind a run to source,
hash the artifact AND record the checkout it was built from: a SHA256
identifies the binary's bytes, and only pairing it with a known-clean checkout
and build record says which source produced them.

**`grad_type_policy` is the policy, not the dtype that ran.** `auto` defers to
the `LLAMA_GRAD_TYPE` environment variable
(`ggml/src/ggml-opt.cpp:644`) and only then to the backend, so this field does
not tell you which precision the job used.

The block exists because a job's config used to name only what the API
accepted, so two runs could differ in `beta2`, in gradient precision, or in
build, and their records would be identical. Cite it when comparing two runs.

A finished job can be removed with `DELETE /v1/diffusion/training/jobs/<id>`,
which also deletes its cache directory and releases its batch; a job that is
still running is refused with `409` (cancel it first). Adapters are left alone.

#### Reproducibility across the 2026-09-07 trainer change

**A loss trace recorded before commit `1804bc294` does not reproduce after it
when `caption_dropout` is 0.** The step loop now draws one RNG value per item
unconditionally and discards it when the rate is 0, where it used to draw only
when the rate was above 0. That was done so two runs differing ONLY in
`caption_dropout` stay step-for-step comparable — the noise and timestep draws
no longer shift when the rate changes — but it moves the stream by one draw per
item for the `caption_dropout == 0` case, which previously took the short path.

Forward reproducibility is unaffected: the same seed, the same batch and the
same build give the same loss trace. Only a comparison ACROSS that commit
diverges, and the divergence is the RNG stream, not a regression — do not chase
it as one. Re-record the baseline on the current build if you need one.

#### `scope`: which modules the adapter adapts

- **`"official"` (the default, 226 pairs).** The image tower: every block's
  attention and MLP, plus `first` and `last.linear`. Runs on any backend and in
  either `cache_mode`.
- **`"full"` (264 pairs).** Adds the 38 **text-side** targets the shipped Krea
  style adapters also carry — `txtfusion.*` (the two refiner stages and the
  12→1 projector), `txtmlp.*`, `tmlp.*` and `tproj.1`.

- **`"attention"` (experimental, opt-in, 140 pairs).** Only
  `blocks.N.attn.{wq,wk,wv,wo,gate}.weight` across the 28 image blocks.
  Excludes block MLPs, `first`, `last.linear`, timestep/text projections and
  all `txtfusion.*` modules. Works with either cache mode and the same backends
  as `"official"`. This narrower upstream long-training option is intended to
  investigate prompt adherence; it is not a validated fix for overfitting or
  collapse and is never automatically selected. Memory admission retains the
  conservative `"official"` estimate and 1.25× margin; taps still pays for the
  refiner, and no full-scope text-side term is charged.

`"full"` has two hard requirements, and a job that misses either is refused
with `400` at the request, before anything is encoded:

1. **`"cache_mode": "taps"`.** The text-fusion layers only exist inside the
   training graph when the refiner runs there, which is what taps mode is. With
   pre-fused text they would receive no gradient and the adapter would ship
   permanently-zero `lora_b` matrices — trained nothing, looking trained.
2. **A CUDA training backend.** This is a statement about the *backend*, not
   about the request: the text-fusion backward contains an `ADD` into a
   permuted gradient view, which ggml's CPU kernels refuse outright and CUDA
   computes exactly (verified bit-identical to a `ggml_cont` reference). The
   refusal names the backend the job would have got. `"force_cpu": true`
   therefore rules `"full"` out.

The job record reports what actually ran: `lora_pairs` (264, 226 or 140) and
`training_backend` (e.g. `"CUDA0"`), beside the requested `config.scope`.

Choosing `"official"` adapts strictly fewer modules than the shipped Krea style
adapters. The *expectation* is weaker **text-conditioned** style transfer —
`"official"` moves the image tower's response to conditioning, not the way a
prompt is fused into it — and that is the gap `"full"` is meant to close.

**That expectation is not yet borne out by measurement.** In the 2026-09-07
acceptance run (below, and in the arch-facts note) two adapters were trained
from the *same* 24-image cel-shaded style batch with the same seed, steps,
rank, learning rate and `cache_mode`, differing only in `scope`, on both
checkpoints. `"full"` cost **+8.8 % per step** and **+2.9 GiB peak VRAM**, and
ended **~2.5 % lower** in last-quarter mean loss. Rendered side by side at a
fixed seed, `"full"` produced a visibly *different* adapter but **not a better
one**: on the trigger prompt it degraded the background into a dithered
texture where `"official"` stayed clean, and on a prompt with no trigger token
it drifted further from the base model than `"official"` did. Treat `"full"`
as a capability whose benefit is still unproven at one dataset and one
hyper-parameter setting, not as the better default.

Every field-shaped mistake is a `400` naming the field (see the table in the
[OpenAPI spec](../tools/server/assets/openapi.json) for the exact message per
field). An unknown `batch` id is `404`, matching `GET`/`DELETE` on the same
resource, rather than folded into the field-validation `400`s.

A successful start answers `202` with `{"id": "job_...", "status":
"pending"}`.

### Job status, events, checkpoints, cancel

`GET .../jobs/{id}` returns the full job record: `status` (`pending` →
`preprocessing` → `training` → one of `completed`/`failed`/`cancelled`),
`step`/`total_steps`, `epoch`/`total_epochs`, `last_loss`, `last_lr`,
`eta_seconds` (`-1` until the first step completes — it is measured from
when stepping began, not from job creation, since preprocessing's cost says
nothing about a step's), the validated `config`, and `checkpoints` (paths,
oldest first).

`GET .../jobs/{id}/events` is SSE: `preprocess`, `step`, `epoch`,
`checkpoint`, `completed`, `failed` and `cancelled` events, each carrying
`type`, `seq`, `created` and `job`. `?seq=<n>` skips already-seen backlog on
reconnect. `step` events are retained for replay only while a job's backlog
is under 1000 entries and stream live-only past that; every other event
type is always replayable, so a client that connects after a long run still
sees the whole epoch/checkpoint/terminal history, ending with `data:
[DONE]`.

Each `step` event also carries `grad_norm` (the PRE-CLIP global gradient norm),
`clip_coef` (the factor that step's gradients were multiplied by:
`clamp(max_grad_norm / clamp(norm, 1e-6, 1e10), 0, 1)`, exactly 1 when clipping
is disabled or nothing needed clipping) and `clipped_steps` (cumulative count
of completed steps whose coefficient was below 1).

**These are telemetry, not a stop condition.** Nothing in the server acts on
them. A step that fails emits no event at all, so none of these ever carries a
stale value from an earlier step.

They exist because collapse and dithering artifacts are invisible to
the loss: a run's output can already be unrecoverable while its loss sits at
the run minimum. **The gradient norm has since been measured and it does not
help either.** On an instrumented 1960-step run whose onset was confirmed by
rendering, the norm at the onset epoch (0.083) was inside its healthy band and
LOWER than at a clean epoch two earlier (0.093); it only rose one to two epochs
after the failure was visible. Peak norm inverts outright.

So do not gate on any of them. Three candidate signals have now been measured
and all three lag: the loss, six static checkpoint weight statistics, and the
gradient norm with its clip coefficient. **Judge an adapter by rendering it.**

Checkpoints are written every `checkpoint_every_epochs` epochs to
`<models_dir>/gen/loras/<output_name>-epoch-<N>.gguf` and registered
immediately (no rescan needed to load one). The final adapter is written to
`<models_dir>/gen/loras/<output_name>.gguf`. Every GGUF carries
`lora.trained_by = "llama"`, `lora.training_job = <job id>`,
`lora.latent_encoding = "qwen-vae-mean-v2"`,
`lora.base_model = <sha256 of the file the TRAINER loaded>` and
`lora.encoded_with = <sha256 of the file that built the caches>`, plus the
ordinary LoRA KVs (`rank`, `alpha`, `name`, `training_steps`,
`base_arch = "krea2"`). In `fused` mode a job whose `base_model` is not the
resident checkpoint is refused, so those two KVs always name the same file
there. They are separate because `taps` mode makes them differ honestly:
`lora.encoded_with` is then the **text encoder's** hash, and `lora.base_model`
the trained checkpoint's, even when that checkpoint is the resident one.

`POST .../jobs/{id}/cancel` is cooperative: the flag is read at the next
step boundary, so the worker finishes its current step, writes a checkpoint
of what it has learned, and ends the job as `cancelled` rather than stopping
mid-step. `400` if the job already reached a terminal state
(`training job '<id>' is not running (status: <status>)`); `404` for an
unknown id.

A job that was `pending`/`preprocessing`/`training` when the server
restarted is marked `failed` with `error: "server restarted"` on the next
startup — this process cannot be the one that was running it — but its
checkpoint list (and the files on disk) are kept, so a partially-trained
adapter from before the restart is still usable.

### Performance

Measured on an NVIDIA RTX PRO 6000 Blackwell (96 GiB, CUDA) —
the first GPU run of this pipeline. One job: the `krea2-base-q8_0`
Q8_0 checkpoint, rank 32, `learning_rate` 1e-4, 300 steps, `batch_size` 4,
512², seed 42, 8 training images, `caption_dropout` 0.1, `max_text_rows` 15.

| | |
|---|---|
| per step (`batch_size` 4 = 4 forward+backward at 512²) | **1.656 s** mean, 1.662 s median, 1.535–1.832 s |
| per item at 512² | **≈ 0.414 s** |
| `started` → last `preprocess` event (job setup + encoding 8 images) | 38 s, of which the 8 VAE/text encodes were ~1 s |
| → first `step` (trainer init + its own 13.85 GiB Q8_0 DiT load) | 7 s |
| 300 steps | 495 s |
| → `finished` (final save + registry add) | 1 s |
| **whole job, `started` → `finished`** | **541 s (9 min)** |
| peak GPU memory, main server pid | **58.5 GiB**, of which 22.7 GiB was the already-resident render pipeline |
| training footprint above that baseline | **35.8 GiB** (13.85 GiB trainer base weights + ~22 GiB working set) |

The 58.5 GiB peak is the maximum of a **5 s `nvidia-smi` sample** of the main
server pid, so it is a lower bound on the true peak; the ~22 GiB working set is
that peak minus the pre-job baseline minus the base GGUF's **nominal file
size**, not a directly measured allocation. The raw sample series was not
retained. Treat it as one rough point, not a calibration.

#### `cache_mode: "taps"` and `scope`, measured 2026-09-07

Four more 300-step jobs on the same host, all `cache_mode: "taps"`, rank 32,
`batch_size` 4, 512², `learning_rate` 1e-4, seed 42, `caption_dropout` 0,
`checkpoint_every_epochs` 0, one 24-image batch (`max_text_rows` **24**).
Per-process VRAM sampled at **1 Hz** for the whole job (finer than the 2026-09-06
run's 5 s), main server pid only.

| trained checkpoint | `scope` | pairs | s/step (mean, median, min–max) | 300 steps | peak, my pid | peak − baseline | last-quarter mean loss |
|---|---|---|---|---|---|---|---|
| Turbo (resident) | `official` | 226 | 1.628, 1.637, 1.554–1.645 | 487 s | 57.62 GiB | 36.07 GiB | 0.04846 |
| Turbo (resident) | `full` | 264 | **1.771**, 1.776, 1.717–1.787 | 530 s | **60.55 GiB** | 38.96 GiB | 0.04730 |
| Base (**not** resident) | `official` | 226 | 1.633, 1.639, 1.562–1.645 | 488 s | 57.62 GiB | 36.03 GiB | 0.04842 |
| Base | `full` | 264 | **1.771**, 1.777, 1.716–1.783 | 530 s | **60.56 GiB** | 39.07 GiB | 0.04710 |

Read off that table:

- **Taps mode is not slower than fused for `official`** — 1.628–1.633 s/step
  here against 1.656 s/step for the 2026-09-06 fused run, i.e. the refiner
  forward the taps path adds is inside the noise of a different batch. What it
  *does* add is memory (next section).
- **`scope: "full"` costs +8.8 % per step and +2.93 GiB of peak VRAM**, and the
  two figures reproduce to within 6 MiB across two different checkpoints.
- Preprocessing 24 images (VAE + 12-tap text encode) took **131 s**; trainer
  init plus its own 13.85 GiB Q8_0 DiT load took a further **41 s**. Whole job,
  submit → `completed`: **659 s** (`official`) / **703 s** (`full`).

**The memory gate's arithmetic against those peaks.** `GET /jobs/<id>` reported
the identical gate for all four jobs (the refiner term keys off `cache_mode`,
not `scope`): `modelled_bytes` 20,595,259,309 (**19.18 GiB** = an 18.79 GiB
estimator term + a 0.393 GiB refiner term at 24 rows), `need_bytes`
40,612,035,544 (**37.82 GiB** = 1.25 × modelled + the 13.85 GiB base GGUF).

| | modelled (derived) | × 1.25 margin | measured working set | verdict |
|---|---|---|---|---|
| taps + `official` | 19.18 GiB | 23.98 GiB | **22.20 GiB** | estimator 13.6 % low; **margin holds**, 8.0 % clear |
| taps + `full` | 19.18 GiB | 23.98 GiB | **25.17 GiB** | estimator 23.8 % low; **margin does NOT hold**, short by 1.19 GiB |

("Measured working set" is peak-minus-baseline minus the base GGUF's nominal
file size, the same convention as 2026-09-06 — a derived figure on top of two
measured ones, not a directly measured allocation.)

So the 1.25× margin is **correctly sized for `official` and too tight for
`full`**: the estimator does not model the 38 `txtfusion.*`/`txtmlp.*`/`tmlp.*`
LoRA pairs' own forward activations and backward gradients, which measured
**+2.93 GiB**, while the refiner term charges the same 0.393 GiB either way.
A `scope: "full"` job could therefore be admitted having reserved ~1.2 GiB less
than it will use. It was not seen to OOM (both `full` jobs completed with
2.4 GiB of card left), but the gate was no longer the guarantee it is for
`official`.

**Fixed** by a scope-dependent term rather than a larger flat margin — a flat
increase would over-refuse every `official` job to pay for a `full` one. The
worker gate now charges `scope: "full"` for:

- the 38 pairs' own LoRA state — `sum(in + out) = 298,765` over
  `txtfusion.*`, `txtmlp.{1,3}`, `tmlp.{0,2}` and `tproj.1`, times rank, times
  four F32 copies (parameter, gradient, AdamW *m* and *v*) = **0.143 GiB** at
  rank 32; and
- **the modulation retention**, which is the bulk. `tmlp.*` and `tproj.1`
  produce `t_mod`, the shared 6×hidden AdaLN vector every one of the 28 blocks
  consumes. Making them trainable forces the gradient back through all 28
  blocks, so each block's four modulation multiplies (pre-scale, post-scale and
  the two gated residuals) must keep their `[hidden, seq]` operand alive until
  backward and materialise a `[hidden, seq]` temporary there. With `official`
  none of that is retained — `t_mod` is a constant and those nodes are
  transient. `28 × 4 × 6144 × seq × 4 B` = **2.686 GiB** at this run's seq 1048.

Together **2.829 GiB** against the measured **+2.93 GiB** (3.4 % low, which the
1.25× margin then covers): `need` becomes 27.5 GiB for these `full` jobs against
their 25.17 GiB working set, 9.3 % clear, while `official` is untouched at
23.98 GiB and 8.0 % clear. Both measured points pass. `GET /jobs/<id>` reports
the split as `memory_gate.text_side_bytes`, which is 0 for every `official` job.

Aspect bucketing gives one job several training-graph shapes, and all of the
above is charged on the **largest** of them by image tokens — every bucket's
graph is built and every one runs, so a gate sized on the mean, or on whichever
bucket comes first, would admit a job that fits its first shape and then aborts
mid-training on a later one, after the whole preprocessing pass has been paid
for. For the Krea-2 set the square bucket *is* the largest (1024 image tokens at
512² against 1008 for 448×576 / 576×448 and 960 for 384×640 / 640×384), so the
measured numbers above are unmoved by bucketing. `GET /jobs/<id>` reports which
bucket was charged as `memory_gate.gate_bucket`, alongside
`memory_gate.modelled_bytes_min_bucket` — what the cheapest bucket would have
cost, never charged, published so that "sized on the largest" is checkable
rather than merely asserted.

Rough sizing from that point: a step costs about `batch_size × 0.41 s` at 512²,
plus a **fixed ~46 s of job overhead** before the first step (setup, encoding,
and the trainer's own model load), so 1000 steps at `batch_size` 4 is a little
under half an hour. Cost is dominated by the fixed 28-block stack rather than
by the item count.

The CPU path is roughly **250× slower per item** (~105 s per item at 256², i.e.
a quarter of the tokens) and exists for correctness only — `force_cpu` is not a
way to train, it is a way to test. For reference, the CPU figures behind that:
73.8 s/step at 128² and 104.6–134.5 s/step at 256² (rank 4, `batch_size` 1),
~16.8 / ~20 GiB peak RSS.

**The memory gate is pessimistic enough to refuse jobs that would fit.** It
assumes 546 text rows because the padded geometry is unknown before
preprocessing; the run above actually needed 15. It quoted 44.5 GiB required
against a real footprint of 35.8 GiB and refused the first attempt with 43.7 GiB
free. If you are refused on a host you believe has room, free memory (unload
other models) or lower `rank`/`resolution` — the estimate cannot currently be
told the true caption length. The *request-time* gate keeps that 546-row
pessimism; the *worker's* gate uses the real row count and is the one measured
in the table above, where the underlying estimate came out **13.6 % low** for
`official` and **23.8 % low** for `full` at the true geometry. Only the 546-row
padding makes the request-time gate conservative overall, so long captions
erode that slack.

**Watch `checkpoint_every_epochs` on small batches.** It counts epochs, not
checkpoints. Eight items at `batch_size` 4 is two steps per epoch, so 300 steps
is 150 epochs — at the default cadence of 1 that is 150 checkpoints, and a
rank-32 Krea-2 adapter is **431 MB each** (~64 GB). Set it from your intended
step count, or 0 to disable intermediate checkpoints.

**Switching adapters is not free at render time.** The first render naming a
LoRA reloads the model from disk and merges every pair: 6.2 s for a 512² Turbo
render with no adapter, **53.4 s** for the same render on the request that
introduces one. Subsequent renders with the same adapter merged are back to the
normal cost.

### What a trained adapter does

The 300-step run above, evaluated on `"a photorealistic red apple on a wooden
table"` (Turbo, 512², seed 42) with and without the adapter at scale 1.0:
**PSNR 18.75 dB** — both renders clean (79k/82k unique colours, no NaN, full
dynamic range), same composition, but the adapter visibly flattened contrast
and deepened the colour. A trained adapter merged at **scale 0.0 produces a
bitwise identical render** to no adapter.

The loss was a weak progress signal in this run: it fell from a first-quarter
mean of 0.067 to a last-quarter mean of 0.058 while single-step values swung
between 0.032 and 0.175 (a fresh timestep and noise draw every step), yet the
resulting adapter changed renders decisively. Note that **this run's training
images were Krea-2's own renders**, so the targets were already close to the
model's distribution and there was little for the loss to travel; a genuinely
out-of-distribution set (photographs, an unfamiliar style) should move it much
further, and a flat curve there would deserve suspicion. Either way, do not
read a flat loss curve alone as "nothing was learned" — render and look.

#### The 2026-09-07 style run, and two things it caught

The four taps-mode jobs above trained on a genuinely out-of-distribution set —
24 cel-shaded full-body character renders on a flat grey backdrop, each caption
led by a rare style trigger token (for example, `cel_style`). The loss did travel further than the
in-distribution 2026-09-06 run (first-quarter 0.105 → last-quarter 0.048 on
Turbo), and every one of the four adapters demonstrably learned the style:
rendered at a fixed seed, all four move an unrelated subject onto a flat grey
backdrop in full-body framing with the training set's desaturated palette.

**1. A distilled checkpoint over-drives at scale 1.0.** The two Turbo adapters,
rendered on the trigger prompt at `scale: 1.0`, collapsed into a dark dithered
texture with no recognisable subject — while the *identical* recipe on Base
(same batch, seed, steps, rank, LR) rendered cleanly. Dropping the same Turbo
adapters to `scale: 0.4` produced clean, clearly styled renders. So this is a
strength problem on a few-step distilled checkpoint, not a broken adapter:
**when you train Turbo, evaluate across scales before concluding anything, and
expect to render below 1.0.** (Two checkpoints is not a root cause; the
mechanism has not been isolated.)

**2. The usual "is it broken?" statistics do not catch it.** Those collapsed
Turbo renders scored **29,560 and 30,910 unique colours**, std 18.5, no NaN,
and a plausible dynamic range — healthier-looking numbers than the *good*
baseline render on one axis. Simple scalar metrics cannot reject collapsed
renders: PSNR, colour count and dynamic range all passed a visibly destroyed
image. The only reliable check is inspecting the rendered PNG.

### Training a specific subject or character LoRA

Subject LoRAs can learn a recognizable character, though current evidence
supports a bounded, prompt-dependent recipe. Earlier experiments preceded the
correction of decoder-only `post_quant_conv` being applied to training VAE
means; new training caches use `qwen-vae-mean-v2` and old targets must be
regenerated.

Across an 11-image portrait character set, two independent training seeds (42
and 123) pass the same eight-image primary panel: identity/outfit 8/8, exact
pose or placement 6/8, and subject-left/object-right layout 2/2. Three-quarter
views remain shallow. This is not evidence that all poses, characters, or styles
are reliable. A tested recipe is:

| Setting | Value |
| --- | --- |
| Training model | Krea2 Base Q8_0 |
| Preprocessing | Preserve the full 768×1376 frame as a 384×688 bucket |
| Scope / rank / alpha | Full / 32 / 32 |
| Learning rate / updates / batch size | 1e-5 / 2816 / 1 |
| Text cache / caption dropout / warmup | Taps / 0 / 0 |
| Generation model | Krea2 Turbo Q8_0 |
| Sampler / steps / CFG / adapter strength | Euler / 10 / 1 / 1 |
| Output dimensions / evaluation seeds | 768×1376 / 2468 and 9753 |

Explicit accessory and placement wording is part of the validated recipe. For
example:

```text
cel_style, subject_token character wearing a brass forearm bracer standing on the left side of the image. On the right side of the image is one red cube, separated by a visible gap. Full body and entire cube visible, flat grey backdrop.
```

Separate stress tests preserve identity but fail strict hidden-face rear views,
goggles over the eyes, and seated hands on knees. Lowering adapter strength to
0.6 or 0.8 loses identity/outfit in the tested rear/goggles panels. Correcting
pose captions preserves the primary result but still fails those four stress
cases. Do not generalize the earlier style adapter's usable strength range to
these character adapters.

An in-context adapter and reference images provide another route through
`POST /v1/images/edits`; the adapter must advertise `lora_in_context` in the
model registry. This is a separate workflow: the current server accepts one
adapter per request, so it cannot stack an in-context adapter with a trained
character adapter. A four-image reference-edit probe preserved likeness and
relative placement but failed its full pose, hand and accessory gate at both
tested grounding sizes. Reference editing is not an established complete fix.

There is no universal seven-presentations-per-image training limit. That was
an observation from earlier faulty-target experiments, not a safe budget rule.
Corrected low-rate runs remain coherent at 256 epochs; other tested
recipes still deteriorate. Choose a fixed evaluation protocol, preserve failed
outputs, and judge checkpoints by their rendered identity, pose and placement.
Finite weights and a decreasing loss do not establish image quality.

The ordinary Images form uses defaults published by the ready resident model:
Krea2 Base currently supplies 28 steps / CFG 5.5, and Turbo 8 / 1. Manual
settings and settings restored from history take precedence; CFG 0 retains its
API meaning of using the model default. The bounded character recipe above uses
an explicit 10-step setting. The form also provides 768×1376 portrait and
1376×768 landscape presets. Select the image adapter and strength in the form;
the image sidebar describes that per-request selection.

### What is unverified

- `grad_type = BF16` gradients explicitly. The GPU run above used the `AUTO`
  default, which resolves to BF16 on a GPU backend, and produced a usable
  adapter with no NaN in 300 steps — so the default path is exercised, but
  `F32` has never been compared against it on GPU.
- Cancelling a job mid-run against a real (non-instant) job.
- Resolutions other than 128²/256² (CPU) and 512² (GPU), and ranks other than
  4 and 32.
- Batches larger than 8 items, items with mixed dimensions, and any job long
  enough to exercise the 1000-event SSE `step`-backlog cutoff.
- Cross-checkpoint training (a `base_model` other than the resident one). In
  `fused` mode it is refused with `400` rather than left to mis-condition
  silently. `cache_mode: "taps"` lifts the refusal and writes a
  checkpoint-independent cache, which the trainer now consumes: the refiner
  runs inside the training graph with the TRAINED checkpoint's own weights, so
  a cross-checkpoint job is supported (and is also what `scope: "full"`
  requires). **VERIFIED 2026-09-07** — see below; this entry is kept only for
  the `fused`-mode half, which is still a refusal by design.
- `LLAMA_KREA2_LORA_FUSED` — the env switch that routes a merged adapter
  through the fused path — is unexercised on every backend by this work. Its
  backward is no longer *wrong* (the transposed-src0 MUL_MAT it emits was fixed
  on CUDA and implemented on CPU), but the plain decomposition remains the
  default: the fused op measured ~4% slower on krea2's shapes.

What **is** verified: training runs end to end on a CUDA backend at 512²; a
trained adapter's tensors apply and merge cleanly (all 226 target pairs, i.e.
452 `lora_a`/`lora_b` tensors) and are
listed by `GET /v1/diffusion/models?category=lora` with
`lora_base_arch: "krea2"` and no rescan; the merged-at-scale-0 adapter is
bitwise identical to no adapter at both the tensor and the rendered-pixel
level; the SSE backlog replays a whole run for a late subscriber; and the
`training_in_progress` 503 fires and clears correctly around a real job.

Additional CUDA verification checks:

- **Cross-checkpoint training works end to end and at the pixel level.** With
  `krea2-turbo-q8_0.gguf` resident, a `cache_mode: "taps"` job naming
  `base_model: krea2-base-q8_0.gguf` was accepted, preprocessed, trained 300
  steps on `CUDA0` and wrote an adapter. Its provenance KVs are honestly split,
  as designed: `lora.base_model` = the **Base** checkpoint's sha256
  (`4f4e42a3…`) while `lora.encoded_with` = the **text encoder**'s
  (`e30b41d2…`), where the two Turbo-trained adapters from the same batch carry
  `lora.base_model` = `0860f571…`. Merged into Base and rendered at a fixed
  seed, it produced a clean, clearly restyled image. (On this fleet the two
  bundles' `Qwen3-VL-4B-Instruct-Q8_0.gguf` are the **same inode**, so the
  "which encoder build" caveat above did not bite here — it still applies where
  the bundles carry different encoder files.)
- **`scope: "full"` trains, checkpoints and renders**: 264 pairs / 528 tensors,
  `training_backend: "CUDA0"`, on both checkpoints. Its *quality* benefit is
  **not** established — see the measured comparison under `scope` above.
- **A 24-item batch** (larger than the previous 8) and `caption_dropout` 0.
- The merged-LoRA refusal fires on the real path: a job submitted while the
  resident model still had an adapter merged failed immediately with
  `the resident model has the LoRA '…' merged into its weights…`, naming
  `POST /v1/diffusion/lora/unload`.

Both directions of the video interlock are covered by
`tools/server/tests/unit/test_diffusion_training.py`, but by *latches* rather
than by real GPU work: `LLAMA_TEST_FAKE_TRAINING_JOB=1` and
`LLAMA_TEST_FAKE_VIDEO_RENDER=1` claim the two exclusivity flags at
startup with nothing behind them. What that proves is the routing and the
refusal text. What it does **not** prove is that the video latch is set and
cleared correctly around a real multi-minute render — that needs a loaded video
model and remains unverified.

## Web UI

The image screen shows a LoRA dropdown and scale slider whenever the loaded
model supports merge-on-load and at least one compatible adapter is listed.
Selecting an in-context adapter reveals up to four reference slots.

## Deploying

Bundles live in `the model bundle configuration`: `krea2-turbo`
and `krea2-base` (DiT, VAE, text encoder, `mmproj`), and one `type: lora`
bundle per adapter with `requires.base_arch: krea2`. Enable them per host with
`llama_gen_bundles_enabled`. Shared components are hardlink-deduplicated on
install, so a host carrying both checkpoints stores the sidecars once.

## Licence

The identity-edit adapter is distributed under the Krea 2 Community licence:
royalty-free commercial use only below USD 1M trailing-twelve-month revenue, and
content filtering plus AI disclosure are required of the deployer. Newt
does not implement either; they belong to the consuming application.


### Experimental Euler Ancestral sampling

Text-to-image requests can opt into rectified-flow Euler Ancestral:

```json
{"prompt":"a dog looking left", "sampler":"euler_ancestral", "eta":1, "seed":0}
```

The Images form exposes this under advanced settings for Krea2. The default
remains deterministic Euler. `eta` must be finite and in [0,1], defaults to1
for ancestral, and is rejected without `sampler: "euler_ancestral"`. Zero eta
reproduces the existing Euler update. Other models and image-edit requests
reject explicit sampler selection. History and reusable settings retain the
sampler, eta and seed; a random ancestral seed is resolved before generation
and returned in the response.

This uses ComfyUI's `sample_euler_ancestral_RF` at commit
`b058ec652802e1de24f1d429b3c7c1fb868f791c`, with flow denoising `x0=x−t*v`.
Both model and update keep Newt's existing rounded millisecond flow
times, so this option does not also change the schedule. Seed0 is valid;
a per-image Gaussian stream uses SplitMix64 mixing with domain tag `KREA2_EA`
to avoid reusing the initial latent's Gaussian draws. Eta is absent from that
seed derivation, so positive-eta comparisons receive matching noise draws.
Final time0 returns the denoised prediction without drawing noise; time1 is
valid. C++ and PyTorch Gaussian generators need not produce identical images.

[Upstream report1053](https://github.com/kohya-ss/musubi-tuner/issues/1053#issuecomment-5381046260)
reported reduced noise artifacts with this sampler. That is a reported
inference mitigation, not evidence that training collapse or pose adherence
is fixed. Evaluate noise quality and prompt control separately.

### ComfyUI scaled-FP8 conversion

For a Krea-2 DiT stored under `model.diffusion_model.*`, use:

```sh
python3 scripts/convert-diffusion.py --model-type dit --arch krea2 \
  --source-prefix model.diffusion_model. --outtype f16 \
  --input checkpoint.safetensors --output checkpoint-f16.gguf
```

The trailing dot strips the namespace for mapping while preserving original
source keys for reads. ComfyUI `float8_e4m3fn` weights are decoded and multiplied
by their scalar `weight_scale` before Krea normalization transforms. Quantization
sidecars are consumed rather than emitted. Unsupported quantization descriptors,
invalid scales, missing tensors, and incomplete conversions fail before writing.

The Quiho `moodyKrea2Mix_v3-Global-FP8` checkpoint converted to 430 model tensors
(448 quantization sidecars consumed). First/last-block sampled weights matched
source dequantization at F16 precision. An isolated CUDA server with the Quiho
abliterated Qwen encoder passed four browser image-generation tests, including
SSE progress and a visually inspected red-cat-on-green-couch result. This verifies
conversion and rendering, not the publisher's claims about unrestricted behavior.

#### Which `--outtype` values actually quantize

`--outtype` accepts `f32`, `f16`, `bf16`, `q4_0`, `q4_1`, `q5_0`, `q5_1`,
`q8_0`, `q4_k`, `q5_k`, `q6_k`, but **the K-quants cannot be written**.
`gguf.quants.quantize` implements only the legacy block types; every K-quant
raises `NotImplementedError`. K-quant *dequantization* is implemented, which is
why reading a community `Q4_K_M` file works while producing one does not.

Until 2026-09-15 that exception was caught per tensor and the weight was written
F16 instead, with a `logger.warning`. `--outtype q4_k` therefore produced a
full-size F16 GGUF whose name claimed 4-bit — a mislabelled file, not a degraded
one: it loads, it renders, and every later reader (operator, bundle manifest,
preflight) believes it is quantized. The converter now refuses an unwritable
`--outtype` up front and no longer falls back to F16 on a per-tensor failure.

So **`q8_0` and `q4_0` are the quantized outputs this toolchain can emit** for a
Krea-2 DiT. There is no GGUF→GGUF route either: `llama-quantize` is built
on `llama_model_quantize` and rejects the file with
`unknown model architecture: 'krea2'`, so a differently-quantized Krea-2 GGUF
must be re-converted from the original safetensors. A real `Q4_K_M` would need a
K-quant encoder in `gguf-py` (ggml has one in C; `gguf-py` does not).

Whatever the `--outtype`, `krea2_keep_f32` still forces F32 for the norm scales,
biases, per-block AdaLN tables and the `first`/`tmlp`/`tproj`/`txtmlp`/`last`
linears, so only the block and refiner matmuls are quantized.

`--outtype q4_0` on the Quiho checkpoint (2026-09-15) produced 430 tensors,
8.3 GB against the F16's 26.3 GB: an identical tensor-name set, the same 174 F32
tensors, and the 256 block/refiner matmuls Q4_0 where the F16 has F16. Note this
checkpoint carries neither `last.down.weight`/`last.up.weight` nor
`tproj.weight` at any `--outtype` — it simply does not have them, unlike
krea2-turbo.
