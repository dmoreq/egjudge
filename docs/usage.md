# `eg-judge` CLI, Serve & Calibration Guide

## Subcommands

- `similarity`: compares `--text-a`/`--text-b`, their `-file` forms, or `{"text_a": ..., "text_b": ...}` on stdin.
- `embed`: prints the pooled, L2-normalised embedding for `--text`, `--text-file`, or `--stdin`.
- `serve`: persistent NDJSON pipe for `similarity` and `embed` requests, with `--max-loaded <N>` (checkpoint cache bound, default `2`) and `--warmup` (one forward pass before the first line).
- `languages`: prints the installed languages, their checkpoints, and thresholds.
- `device-info`: prints the selected device (`metal` or `cpu`), language, model directory, `recipe_threshold`, and `effective_threshold` without loading weights.

## Languages & Registry (`index.json`)

One checkpoint per source language. The model root (`$EG_ENGRAM_MODELS`, default `~/.engram/judge/models`) holds `index.json`:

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
- `$EG_JUDGE_MODEL` overrides the registry to point at a single checkpoint directory.

## Persistent `serve` Pipe

`serve` loads checkpoints on demand and answers one NDJSON line per request until stdin closes:
- Similarity: `{"text_a": "...", "text_b": "..."}`
- Embedding: `{"text": "..."}`
- Optional `"language": "python"|"rust"|"typescript"`

`--max-loaded <N>` bounds the LRU checkpoint cache (default `2`, `0` rejected). `--warmup` preloads the default language and runs one forward pass before the first request, eliminating cold Metal compilation latency. Each request line is capped at `256 KiB`; malformed lines return `{"decision":"error","error":...}` without terminating the pipe.

## Stdin Batch (`--stdin`)

`similarity --stdin` and `embed --stdin` read newline-delimited JSON (up to `1 MiB` total), load the checkpoint once, and emit one output line per input item with `"index"` when `N > 1`.

## Syntax Penalty & Threshold Resolution

- Decision similarity is `cosine(a, b) * syntax_factor(a, b)` (`bi_encoder::syntax_factor`), which scales down short or repetitive boilerplate pairs without affecting `embed` vectors.
- Threshold precedence: `--threshold` > `index.json` language threshold > `--recipe FILE` > `0.5`.

## CLI Flags & Exit Codes

- `--device auto|cpu|metal`: selects backend (Metal failure warns on stderr and falls back to CPU).
- `--dtype f16|f32`: selects compute weight dtype (`f16` default).
- `--max-len <N>`: overrides sequence length cap per side.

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
