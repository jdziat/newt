# Security Policy

- [**Reporting a vulnerability**](#reporting-a-vulnerability)
- [**Scope**](#scope)
- [**Using Newt securely**](#using-newt-securely)
  - [Untrusted models](#untrusted-models)
  - [Untrusted inputs](#untrusted-inputs)
  - [Untrusted networks & distributed collectives](#untrusted-networks--distributed-collectives)
  - [Server training & S3 checkpoint backups](#server-training--s3-checkpoint-backups)
  - [Multi-tenant environments](#multi-tenant-environments)

## Reporting a vulnerability

If you discover a security vulnerability in Newt, please report it privately rather than opening a public GitHub issue.

- **Newt-specific vulnerabilities**: open a private [GitHub Security Advisory](https://github.com/jdziat/newt/security/advisories/new).
- **Upstream `llama.cpp` / `ggml` vulnerabilities**: if the issue also affects upstream `ggml-org/llama.cpp`, please coordinate disclosure with upstream via [ggml-org/llama.cpp security advisories](https://github.com/ggml-org/llama.cpp/security/advisories/new) as well.

Please include a minimal reproduction or Proof-of-Concept and allow reasonable time (typically up to 90 days) to investigate and ship a fix before public disclosure.

## Scope

In scope:
- `src/**/*`
- `ggml/**/*`
- `common/**/*`
- `gguf-py/**/*`
- `tools/server/*` (excluding WebUI cosmetic issues, experimental features, and DoS bugs on unauthenticated endpoints)

Out of scope:
- Third-party vendored code under `vendor/` (report directly to the upstream project)
- Vulnerabilities resulting from exposing unauthenticated inference, RPC, distributed collective, or training endpoints to untrusted networks

## Using Newt securely

### Untrusted models
Always load and run untrusted GGUF models or adapters inside an isolated sandbox (container or VM) with minimal filesystem and network privileges. Verify checksums for downloaded artifacts before loading them.

### Untrusted inputs
Model inputs (text, images, audio, video, chat templates) and generated outputs should be treated as untrusted. Run inference with least privilege, keep dependencies updated, and sanitize any model output before rendering or passing it to downstream tools.

### Untrusted networks & distributed collectives
Do **not** expose any of the following directly to untrusted networks:
- `llama-server` without `--api-key` and TLS/reverse-proxy protection
- `rpc-server` / GGML RPC backends
- Distributed collective transports (`llama-tp-worker`, TCP/NCCL rings, EP/DP workers) — these use unauthenticated binary wire protocols intended strictly for trusted, isolated private networks or VLANs

### Server training & S3 checkpoint backups
- Do not expose server-managed training endpoints to untrusted users.
- Provide S3-compatible object storage credentials exclusively via environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) or a secrets manager — never commit credentials or pass secrets directly in CLI arguments where other local users can inspect process lists.

### Multi-tenant environments
If running multiple models or tenants on shared hardware, enforce strict process, container, network, and GPU isolation. GPU memory and microarchitectural side channels can leak state across co-resident workloads.
