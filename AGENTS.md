# Repository Agent Rules (`eg-judge` / `engram-judge`)

Binding repository conventions for `eg-judge` (`engram-judge`): an offline-first ModernBERT bi-encoder for semantic code similarity and embedding generation.

## 1. Architecture & Safety Invariants (Non-Negotiable)

- **Local-First & Zero Outbound Network**:
  - Zero outbound network access, zero background daemons, and zero Python at runtime.
  - Model weights, tokenizer, and config are loaded strictly from local disk (`--model DIR` or `$EG_ENGRAM_MODELS`, defaulting to `~/.engram/judge/models`).
- **Zero Filesystem Writes**:
  - Runtime filesystem writes and deletes are forbidden anywhere in `src/`.
  - Files under `src/` must never reference agent-configuration tokens (`AGENTS.md`, `CLAUDE.md`, `.claude`, `.codex`, `settings.json`, `keychain`, `credentials`, `hook_file`, `pre-commit`). Enforced by [`tests/scripts/write_path_check.sh`](tests/scripts/write_path_check.sh).
- **Rust & Dependency Discipline**:
  - Maintain MSRV `1.90` (`edition = "2021"`).
  - Zero `unsafe` code anywhere in `src/` or `tests/`.
  - Keep [`tests/scripts/allowlist.txt`](tests/scripts/allowlist.txt) synchronized with `Cargo.lock` (`bash tests/scripts/allowlist_check.sh Cargo.lock`).
  - Hard 500 LOC limit per `.rs` file, zero personal paths/secrets, and zero emojis/sparklines. Enforced by [`tests/scripts/hygiene_check.sh`](tests/scripts/hygiene_check.sh).

## 2. Codebase Layout

| Subsystem | Files | Responsibility |
|---|---|---|
| CLI & Entrypoint | [`src/cli.rs`](src/cli.rs), [`src/main.rs`](src/main.rs), [`src/lib.rs`](src/lib.rs), [`src/run.rs`](src/run.rs), [`src/error.rs`](src/error.rs), [`src/device.rs`](src/device.rs) | `clap` subcommands (`similarity`, `embed`, `serve`, `languages`, `device-info`), input validation, Metal/CPU selection, exit-code mapping |
| Model & Tokenizer | [`src/model/mod.rs`](src/model/mod.rs), [`src/model/attention.rs`](src/model/attention.rs), [`src/model/encoder.rs`](src/model/encoder.rs), [`src/model/batch.rs`](src/model/batch.rs), [`src/model/rope.rs`](src/model/rope.rs), [`src/model/norm.rs`](src/model/norm.rs), [`src/config.rs`](src/config.rs), [`src/tokenizer.rs`](src/tokenizer.rs) | SafeTensor loading, INT8 dequantisation, lazy INT8 embeddings, chunked Metal SWA SDPA, batched forward pass, ModernBERT encoder, BERT-style tokenization |
| Bi-Encoder & Batch | [`src/bi_encoder.rs`](src/bi_encoder.rs), [`src/embed_cache.rs`](src/embed_cache.rs), [`src/batch.rs`](src/batch.rs), [`src/serve.rs`](src/serve.rs), [`src/recipe.rs`](src/recipe.rs), [`src/languages.rs`](src/languages.rs) | L2-normalised embeddings, LRU embedding cache, cosine similarity, `syntax_factor`, bounded NDJSON `--stdin`, persistent `serve` loop, per-language checkpoint registry |
| Offline Scripts & Tests | [`scripts/`](scripts/), [`tests/cli.rs`](tests/cli.rs), [`tests/serve.rs`](tests/serve.rs), [`tests/tokenizer.rs`](tests/tokenizer.rs), [`tests/e2e_synthetic.rs`](tests/e2e_synthetic.rs), [`tests/scripts/`](tests/scripts/) | Offline quantisation/eval scripts, CLI contract tests, static invariant gates |
| Docs & Model Reports | [`docs/usage.md`](docs/usage.md), [`docs/models/python-6l.md`](docs/models/python-6l.md), [`docs/models/rust-6l.md`](docs/models/rust-6l.md), [`docs/models/typescript-6l.md`](docs/models/typescript-6l.md), [`docs/reports/2026-12-16_v3-benchmark-report.md`](docs/reports/2026-12-16_v3-benchmark-report.md), [`docs/reports/2026-12-14_kaggle-llm-head-to-head-benchmark.md`](docs/reports/2026-12-14_kaggle-llm-head-to-head-benchmark.md), [`docs/reports/2026-12-14_model-engineering-playbook.md`](docs/reports/2026-12-14_model-engineering-playbook.md) | CLI/`serve` guide, per-language model cards, benchmark reports, and consolidated engineering playbook |

## 3. Comparison Reports (Binding)

- Every report that compares model arms, quantisation levels, or runtime variants must lead with
  **Python and Rust performance**, then **p50 latency**, **peak RAM**, and **disk size**.
- Report Python and Rust as separate columns. Never publish a pooled average that hides one of them.
- Performance columns: Python S1 F1, Python S4 near-miss F1/AUC, Rust S4 near-miss F1/AUC.
  Name the exact slice and protocol for each number.
- Report latency as p50 (ms/pair) with the device named, plus p95 when available. Report RAM as
  peak RSS in MB, disk as the on-disk checkpoint size in MB.
- Mark an unmeasured cell `not measured`; never infer a latency, RAM, or disk value from a sibling
  architecture and present it as measured. A derived estimate must say `estimated` and show the basis.
- Keep the protocol label in the table header. Do not mix arms measured under different threshold
  or veto settings in one comparison.
- A cross-arm comparison needs at least Python S1, Rust S4, p50, and disk for every arm listed.
  If a row misses one of these, drop the row or mark it incomplete instead of publishing it.

## 4. Verification Commands

Run all gates before committing runtime changes:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
bash tests/scripts/allowlist_check.sh Cargo.lock
bash tests/scripts/write_path_check.sh
bash tests/scripts/hygiene_check.sh
```
