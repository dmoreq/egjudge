# `eg-judge` CLI, Serve & Calibration Guide

## Request Flow

```mermaid
flowchart LR
  In["CLI / --stdin / serve"] --> Reg["Registry (index.json)"]
  Reg --> Cache["EmbedCache (LRU)"]
  Cache -->|miss| Model["INT8 ModernBERT (Metal / CPU)"]
  Model --> Score["cosine * syntax_factor"]
  Cache -->|hit| Score
  Score --> Out["NDJSON Verdict"]
```

## Subcommands

```mermaid
sequenceDiagram
    participant Client as engram (CLI / MCP)
    participant Pipe as eg-judge serve (stdin/stdout)
    participant Cache as EmbedCache (LRU)
    participant Model as INT8 ModernBERT (Metal/CPU)

    Client->>Pipe: {"text_a":"...","text_b":"..."}
    Pipe->>Cache: lookup normalized text
    alt cache miss
        Pipe->>Model: batched forward pass
        Model-->>Pipe: L2-normalized vectors
        Pipe->>Cache: insert
    end
    Pipe-->>Client: {"decision":"...","similarity":0.86,"latency_ms":2.4}
    Client->>Pipe: EOF
    Pipe-->>Client: clean exit 0
```

- `similarity`: compares `--text-a`/`--text-b`, their `-file` forms, or `{"text_a": ..., "text_b": ...}` on stdin.
- `embed`: prints the pooled, L2-normalised embedding for `--text`, `--text-file`, or `--stdin`, with optional `--task <code|query|similarity>` (Matryoshka `128d`/`384d` prefix-aware retrieval).
- `serve`: persistent NDJSON pipe for `similarity` and `embed` requests, with `--max-loaded <N>` (checkpoint cache bound, default `3`), `--warmup`, and `--no-cache` (for cold-start/memory benchmarks).
- Crate `egr-judge` (`engram_judge::JudgeEngine`) & `engram-judge-core`: in-process Rust library API used directly by `engram` (`--features judge`) with zero IPC overhead.
- `languages`: prints the installed languages, their checkpoints, and thresholds.
- `device-info`: prints the selected device (`metal` or `cpu`), language, model directory, `recipe_threshold`, and `effective_threshold` without loading weights.

## Languages & Registry (`index.json`)

One checkpoint per source language. The model root (`$EG_ENGRAM_MODELS`, default `~/.engram/judge/models`) holds `index.json`. This example registers the published `v3` checkpoints (see the README Quick Start):

```json
{
  "schema": 1,
  "default": "python",
  "languages": {
    "python": {"dir": "python-6l", "checkpoint": "engram/python-6l-v3", "threshold": 0.5702, "max_len": 512},
    "rust": {"dir": "rust-6l", "checkpoint": "engram/rust-6l-v3", "threshold": 0.666, "max_len": 2048},
    "typescript": {"dir": "typescript-6l", "checkpoint": "engram/typescript-6l-v3", "threshold": 0.65, "max_len": 1024}
  }
}
```

- `--language <LANG>` (env `EG_ENGRAM_LANGUAGE`) selects the checkpoint per call.
- `serve` accepts an optional `"language"` field per request line, serving all installed languages from one coprocess.
- Model root precedence: `--model DIR` > `$EG_ENGRAM_MODELS` > `~/.engram/judge/models` (when `index.json` exists) > `$EG_JUDGE_MODEL` (single-checkpoint fallback) > `~/.engram/judge/models`.
- A root without `index.json` is treated as a bare single checkpoint serving `python` at the default threshold (`0.5`), unless `--recipe FILE` names a recipe. `index.json` is capped at `256 KiB`.

## Persistent `serve` Pipe

`serve` loads checkpoints on demand and answers one NDJSON line per request until stdin closes:
- Similarity: `{"text_a": "...", "text_b": "..."}`
- Embedding: `{"text": "..."}`
- Batch embedding: `{"texts": ["...", "..."]}` (`1` to `32` non-empty texts, returns `{"language": "...", "embeddings": [[...]]}`)
- Optional `"language": "python"|"rust"|"typescript"`

`--max-loaded <N>` bounds the LRU checkpoint cache (default `2`, `0` rejected). `--warmup` preloads the default language and runs one forward pass before the first request, eliminating cold Metal compilation latency. Each request line is capped at `256 KiB`; malformed lines return `{"decision":"error","error":...}` without terminating the pipe.

## Stdin Batch (`--stdin`)

`similarity --stdin` and `embed --stdin` read newline-delimited JSON (up to `1 MiB` total), load the checkpoint once, and emit one output line per input item with `"index"` when `N > 1`.

## JSON Output Schemas

- `similarity`: `{"language": "...", "decision": "duplicate"|"distinct", "similarity": <f32>, "threshold": <f32>, "latency_ms": <f64>, "device": "metal"|"cpu", "index": <usize?>}`
- `embed`: `{"language": "...", "dim": <usize>, "device": "metal"|"cpu", "checkpoint": "...", "embedding": [<f32>, ...], "index": <usize?>}`
- `serve` pair (`{"text_a": "...", "text_b": "..."}`) / batch (`{"pairs": [{"text_a": "...", "text_b": "..."}, ...]}`): returns `SimilarityVerdict` (or `{"language": "...", "verdicts": [...]}`) with optional telemetry fields `raw_cosine`, `syntax_factor`, `veto_reason`, `truncated_count`.
- `serve` stats (`{"op": "stats"}`): returns `{"device", "fallback_reason", "max_loaded", "loaded_languages", "loads", "evictions", "total_load_ms", "load_ms", "cache": {"hits", "misses", "evictions", "entries", "capacity"}}` without loading weights (`--max-loaded` defaults to `3`).
- `serve` batch (`{"texts": [...]}`): `{"language": "...", "embeddings": [[<f32>, ...], ...]}`
- `languages`: `{"schema": 1, "root": "...", "default": "...", "languages": [{"language", "dir", "checkpoint", "threshold", "max_len", "default"}]}`
- `device-info`: `{"device", "fallback_reason", "language", "model", "checkpoint", "recipe_threshold", "effective_threshold", "max_len"}`

## Syntax Penalty & Threshold Resolution

- Decision similarity is `cosine(a, b) * syntax_factor(a, b)` (`bi_encoder::syntax_factor`), which scales down short or repetitive boilerplate pairs without affecting `embed` vectors.
- Threshold precedence: `--threshold` > `index.json` language threshold > `--recipe FILE` > `0.5`.

## CLI Flags & Exit Codes

- `--device auto|cpu|metal`: selects backend (Metal failure warns on stderr and falls back to CPU).
- `--dtype f16|f32`: selects compute weight dtype (`f16` default).
- `--max-len <N>`: overrides sequence length cap per side (precedence: `--max-len` > `index.json` `max_len` > `512`, clamped to `[8, 8192]`).
- `--text-file`, `--text-a-file`, `--text-b-file`: require regular (non-symlink) UTF-8 files capped at `1 MiB`.

| Item | Value |
| --- | --- |
| `exit 0` | Verdict produced |
| `exit 1` | Malformed input (empty text, bad JSON, stdin > 1 MiB) |
| `exit 2` | Invalid CLI usage (`clap`) |
| `exit 6` | Model, tokenizer, I/O, or device failure |
| Network / Writes | Zero network requests, zero filesystem writes |

## Source Layout & Verification

```text
src/
  model/attention.rs  Exact chunked sliding-window SDPA on Metal
  model/encoder.rs    ModernBERT forward (RoPE, split GeGLU, global + sliding)
  model/norm.rs       Fused layer norm for bias-free checkpoints
  model/rope.rs       RoPE tables and grow-to-max_len cache
  model/batch.rs      Batched forward pass
  model/mod.rs        Checkpoint loader, lazy INT8 embeddings, pooling
  embed_cache.rs      In-process embedding cache for serve
  bi_encoder.rs       Tokenizer, syntax_factor, similarity & batch dispatch
  serve.rs            Persistent NDJSON pipe with LRU encoder cache
```

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
```
