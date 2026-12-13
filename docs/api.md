# Server & OpenAPI Reference

`llama-server` exposes an OpenAI-compatible HTTP API, embedded WebUI, and native endpoints for multimodal inference, image/video diffusion, Chronos-2 time-series forecasting, and server-managed fine-tuning jobs.

- **OpenAPI 3.1 Specification**: [Download `openapi.yaml`](openapi.yaml)
- **Live Swagger UI**: When running `llama-server`, open `http://<host>:<port>/docs` (raw spec at `GET /openapi.json`).

## Starting `llama-server`

```bash
./newt/bin/llama-server \
  -m model.gguf \
  -ngl 99 \
  --host 0.0.0.0 \
  --port 8080 \
  -c 8192
```

## Core Endpoints

=== "Health & Models"

    ```bash
    curl -s http://127.0.0.1:8080/health
    curl -s http://127.0.0.1:8080/v1/models
    ```

=== "Chat Completions"

    ```bash
    curl -s http://127.0.0.1:8080/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "default",
        "messages": [
          {"role": "system", "content": "You are a concise systems assistant."},
          {"role": "user", "content": "Explain tensor parallelism in two sentences."}
        ],
        "max_tokens": 128,
        "temperature": 0.2
      }'
    ```

## Extended Newt API Surface

| Capability | Guide | Primary Endpoints |
|---|---|---|
| Image Generation (Krea-2 / Flux / SD3 / SDXL) | [Krea-2 Image API](krea2.md) | `POST /v1/images/generations`, `POST /v1/images/edits` |
| Video Generation & LTX-2.5 Training | [LTX-2.5 Video Training](ltx25-training-jobs.md) | `POST /v1/videos/generations`, `/v1/ltx2/training/jobs` |
| Time-Series Forecasting (Chronos-2) | [Chronos-2 Forecast API](chronos-forecast-hardening.md) | `POST /v1/forecast` |
| Native Fine-Tuning & Embeddings | [Multi-GPU Training](multi-gpu-training.md), [Embedding Fine-Tuning](embedding-finetune.md) | `POST /v1/fine-tuning/jobs`, `GET /v1/fine-tuning/jobs` |
| Function Calling & Structured Output | [Function Calling](function-calling.md), [Constrained Decoding](llguidance.md) | `POST /v1/chat/completions` (`tools`, `response_format`) |
