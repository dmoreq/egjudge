# Security Policy

## Runtime Guarantees

`engram-judge` (`eg-judge`) is designed for local, air-gapped execution:

- **Zero runtime network access**: Model inference runs locally over Safetensors weights (`--model`, default `~/.engram/judge/models`); no telemetry, model downloads, or external HTTP requests occur at runtime.
- **Bounded input**: `serve` and `--stdin` batch modes enforce strict per-line and total byte caps (`batch::read_bounded`) to prevent unbounded memory growth on malformed NDJSON input.
- **Zero `unsafe` Rust**: Production and test code forbid `unsafe` blocks.

## Reporting a Vulnerability

If you discover a security issue (for example, an input-parsing panic, unbounded allocation, or path traversal in model registry loading):

1. Avoid opening a public issue with exploit details.
2. Report privately via GitHub Security Advisories on `dmoreq/engram-judge`.
3. Include minimal reproduction steps and the `eg-judge --version` output.
