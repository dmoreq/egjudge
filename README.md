<p align="center">
  <img src="assets/hero.svg" width="100%" alt="engram-judge (eg-judge) — Offline Semantic Judge & ModernBERT Bi-Encoder" />
</p>

Offline semantic judge for `engram`'s gray-zone code similarity and embedding tasks.

The binary, `eg-judge`, runs a local ModernBERT bi-encoder on Metal or the CPU, with no network,
no daemon, and no Python at runtime. One JSON line per call.

## Shipping artifacts

Two 6-layer ModernBERT bi-encoders quantised to per-row INT8 (`scripts/quantize.py`):

| Language | Checkpoint | Hub repository | Disk | `s1` AUC (F1) | p50 (Metal) | Peak RSS | Default `max_len` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `python` | `engram/python-6l` (`v2`) | [DMoreQ/engram-judge-python](https://huggingface.co/DMoreQ/engram-judge-python) | 27.9 MB | 1.000 (1.000, `bench/`) | 5.9–10.0 ms | 124.8 MB | 512 |
| `rust` | `engram/rust-6l` (`v2`) | [DMoreQ/engram-judge-rust](https://huggingface.co/DMoreQ/engram-judge-rust) | 27.9 MB | 1.000 (0.966, `bench/`) | 5.35 ms (S1) | 118.8 MB | 2048 |

**Naming & Context Window**: `-6l` denotes **6 transformer layers** (distilled from a 10-layer teacher via Block Influence), not an experiment or option ID; directory names are configurable in `index.json`. `python-6l` defaults to `max_len = 512`, while `rust-6l` defaults to `max_len = 2048` because Rust snippets have a `766`-token median (`1,245` p90), where `512` truncates `77.3%` of pairs.

`owl-int4` (12 layers, 4 languages) stays on the Hub as a superseded release.

## Documentation

- **Python model report & Hub card**: [docs/models/python-6l.md](docs/models/python-6l.md)
- **Rust model report & Hub card**: [docs/models/rust-6l.md](docs/models/rust-6l.md)
- **Consolidated model engineering playbook**: [docs/reports/2026-12-14_model-engineering-playbook.md](docs/reports/2026-12-14_model-engineering-playbook.md)

## Languages

One checkpoint per source language. The model root holds `index.json`:

```json
{"schema": 1, "default": "python",
 "languages": {
   "python": {"dir": "python-6l", "checkpoint": "engram/python-6l", "threshold": 0.7265, "max_len": 512},
   "rust":   {"dir": "rust-6l",   "checkpoint": "engram/rust-6l",   "threshold": 0.538, "max_len": 2048}
 }}
```

- `--language <LANG>` (env `EG_ENGRAM_LANGUAGE`) picks the checkpoint per call.
- `languages` prints the installed set; an unknown language is an input error naming the set.
- `serve` accepts `"language"` per request line, so one pipe serves every installed language.
- A root without `index.json` is a single checkpoint and answers as `python`.
- `$EG_ENGRAM_MODELS` sets the root (default `~/.engram/judge/models`); `$EG_JUDGE_MODEL` still
  points at one checkpoint.

## Quick start

```sh
# registry root: download Python and Rust checkpoints into ~/.engram/judge/models/
hf download DMoreQ/engram-judge-python --local-dir ~/.engram/judge/models/python-6l
hf download DMoreQ/engram-judge-rust   --local-dir ~/.engram/judge/models/rust-6l
cat <<'JSON' > ~/.engram/judge/models/index.json
{"schema":1,"default":"python","languages":{"python":{"dir":"python-6l","checkpoint":"engram/python-6l","threshold":0.7265,"max_len":512},"rust":{"dir":"rust-6l","checkpoint":"engram/rust-6l","threshold":0.538,"max_len":2048}}}
JSON
export EG_ENGRAM_MODELS=~/.engram/judge/models

cargo run --release -- similarity --language rust \
    --text-a "fn total(x: &[i32]) -> i32 { x.iter().sum() }" \
    --text-b "fn sum_all(arr: &[i32]) -> i32 { let mut s = 0; for v in arr { s += v; } s }"
```

```json
{"language":"rust","decision":"duplicate","similarity":0.868,"threshold":0.538,"latency_ms":72.3,"device":"metal"}
```

Subcommands:

- `similarity`: compares `--text-a`/`--text-b`, their `-file` forms, or `{"text_a": ..., "text_b": ...}` on stdin.
- `embed`: prints the pooled, L2-normalised embedding for `--text`, `--text-file`, or `--stdin`.
- `serve`: persistent NDJSON pipe for `similarity` and `embed` requests, with `--max-loaded <N>`
  (checkpoint cache bound, default `2`) and `--warmup` (one forward pass before the first line).
- `languages`: prints the installed languages, their checkpoints and thresholds.
- `device-info`: prints the selected device (`metal` or `cpu`), language, model directory,
  `recipe_threshold` (registry threshold, else recipe) and `effective_threshold` (what the encoder
  receives without `--threshold`) without loading weights.

## Persistent serve pipe

`serve --model DIR` loads the checkpoint once and answers one NDJSON request line per verdict
line until stdin closes:
- `{"text_a": "...", "text_b": "..."}` for similarity
- `{"text": "..."}` for embeddings
- `"language": "python"` optional on either shape; omitted, the CLI language applies

`--max-loaded <N>` bounds the checkpoint cache (default `2`, least recently used is evicted;
`0` is rejected). `--warmup` preloads the served language and runs one forward pass before the
first request, so the first caller does not pay cold Metal compilation.

Each request line is capped at 256 KiB. A malformed, non-UTF-8, or over-cap line answers
`{"decision":"error","error":...}` and keeps the session alive — one bad request never kills the
pipe for the callers behind it. This is the transport `eg mcp` uses for its coprocess session.

## Syntax penalty

The decision similarity is the raw cosine times a deterministic shape factor
(`bi_encoder::syntax_factor`): pairs of very short snippets or keyword-repetitive boilerplate sit
on an inflated cosine baseline (unrelated one-liners score ~0.7), so the factor scales the raw
cosine down — never up — by length tier and distinct-token ratio. `embed` output is unaffected.

## Stdin batch (`--stdin`)

`similarity` and `embed` accept `--stdin`: read newline-delimited JSON, one item per line, and
print one verdict or embedding line in the same order. Shapes: `{"text_a","text_b"}` for
`similarity`, and `{"text"}` for `embed`. With more than one item, every output line carries
`"index"`. The stdin payload is capped at 1 MiB. One invocation loads the checkpoint once, so a
batch of N items pays the cold start cost one time.

## Contract

| item | value |
| --- | --- |
| stdout | one JSON line per item (one without `--stdin`) |
| exit `0` | verdict produced |
| exit `1` | malformed input (empty text, bad JSON, bad recipe or device, stdin over 1 MiB) |
| exit `2` | invalid CLI usage (clap) |
| exit `6` | model, tokenizer, I/O or device failure |
| network | none |
| writes | none |

- `--device auto|cpu|metal` selects the backend; a Metal failure warns on stderr and falls back to CPU.
- `--dtype f16|f32` picks the weight dtype (default `f16` for the F16 resident memory floor; pass `--dtype f32` for reference numerics).
- `--max-len` caps tokens per side (defaults to the language's `max_len` in `index.json`, else `512`).

## Calibration

Each shipped INT8 checkpoint (`engram/python-6l`, `engram/rust-6l`) has its calibrated decision
threshold registered in `index.json` (`python`: `0.7265`, `rust`: `0.538`) and `recipe.json`.

`eg-judge` resolves thresholds in order: `--threshold` > `index.json` language threshold >
`--recipe FILE` > default `0.5`.

## Measured results

| checkpoint | precision | slice | F1 (AUC) | p50 Metal | Peak RSS | Disk |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `engram/python-6l` (`v2`) | INT8 | `bench/` `S1` Python (`n=200`, `t=0.7265`) | 1.000 (1.000) | 10.0 ms (`5.9 ms` Hybrid) | 124.8 MB | 27.9 MB |
| `engram/rust-6l` (`v2`) | INT8 | `bench/` `S1` Rust (`n=60`, `t=0.538`) | 0.966 (1.000) | 5.35 ms | 118.8 MB | 27.9 MB |

## Verification

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
bash tests/scripts/allowlist_check.sh Cargo.lock
bash tests/scripts/write_path_check.sh
bash tests/scripts/hygiene_check.sh
```

## Layout

```
src/
  model/attention.rs Exact chunked sliding-window SDPA on Metal (`O(seq * radius)`)
  model/encoder.rs   ModernBERT forward: embeddings, fused RoPE, split GeGLU, global + sliding attention
  model/norm.rs      fused layer norm for bias-free checkpoints
  model/rope.rs      RoPE tables and the grow-to-`max_len` cache
  model/mod.rs       checkpoint loader, INT8 dequant, lazy INT8 embeddings, forward, pooling
  tokenizer.rs       BPE tokenizer wrapper, BERT-style encode
  bi_encoder.rs      pooled embedding, cosine similarity, syntax penalty
  batch.rs           bounded reader and --stdin NDJSON parser
  languages.rs       per-language checkpoint registry (index.json)
  recipe.rs          optional calibration recipe loader
  serve.rs           persistent stdio request/verdict loop
  run.rs, cli.rs     subcommands, stdin/file inputs, exit codes
scripts/
  quantize.py        FP16 / INT8 checkpoint quantiser with --verify
  publish_model.sh   upload a checkpoint to the Hub
docs/
  models/            per-language model reports & Hugging Face cards (python-6l.md, rust-6l.md)
  reports/           consolidated model engineering playbook
tests/
  cli.rs             exit codes and command surface
  serve.rs           serve protocol: exit codes, warmup, LRU bound, UTF-8 lines
  tokenizer.rs       loader contract: CLI length budget, capped config reads
  e2e_synthetic.rs   synthetic F16 + INT8 checkpoints driven through the binary
  scripts/           allowlist, write-path, and hygiene checks
```

## Limits

- Pooled bi-encoder embeddings lose single-token operator/literal differences (`s2_rust_mutants` AUC `0.6573` on `rust-6l`; `Python S4` AUC `0.3738` on `python-6l`). `engram`'s deterministic detectors and code graph resolve that band.
- The first Metal call compiles kernels: a cold `similarity` takes ~9 s; warm calls take ~9.6 ms for Python (`max_len=512`) and ~41.4 ms for Rust (`max_len=2048`).
- Batch size is one; the encoder skips padding masks.
- INT8 shrinks both disk and embedding RAM: `tok_embeddings` stays INT8 on device and dequantises only the looked-up tokens per forward pass; transformer weights unpack to `--dtype` (`f16` by default; pass `--dtype f32` for reference numerics).
