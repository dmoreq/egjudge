# Changelog

All notable changes to `engram-judge` are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- Download released v3 checkpoints directly with curl. The README demo uses a temporary registry, and Quick Start preserves an existing registry.
- Document verified tarball installation, the Linux glibc requirement, and the default threshold for a standalone checkpoint.
- Record the demo with the documented `--model` argument.

## [1.3.0] - 2026-12-19

### Added
- Tag-driven Release workflow (`.github/workflows/release.yml`): gate, prebuilt `eg-judge` binaries for macOS arm64/Intel and Linux x86_64 (`eg-judge-<tag>-<target>.tar.gz` + `.sha256`), GitHub release notes, and an optional Homebrew tap update (needs a `HOMEBREW_TAP_TOKEN` secret).
- Homebrew formula template [`scripts/homebrew/eg-judge.rb.tmpl`](scripts/homebrew/eg-judge.rb.tmpl); installs with `brew install dmoreq/tap/eg-judge`.
- Demo GIF `assets/demo.gif`, recorded from `assets/demo.tape`, under the README "Try it in 30 seconds" block.

### Changed
- **Cargo package `engram-judge` -> `egr-judge`**: the name `engram-judge` on crates.io belongs to an unrelated project. Everything else keeps the `engram-judge` name: library `engram_judge` (`use engram_judge::...`), binary `eg-judge`, repository, and model repositories. `engram-judge-core` is unchanged.
- Workspace version `1.2.0` -> `1.3.0` for both crates.
- **README**: opens with a one-line value statement and a 30-second quick start with the demo GIF; benchmarks and architecture follow the usage sections. The `similarity` sample output now shows the fields the CLI prints (`vetoed`, `raw_cosine`, `syntax_factor`).

## [1.2.0] - 2026-12-17

### Added
- Split pure-Rust zero-dependency core crate [`crates/engram-judge-core`](crates/engram-judge-core) (`f16` dot/truncate, `syntax`, `veto`, `languages`) from Candle inference (`engram-judge::JudgeEngine` in `src/engine.rs`).
- `--no-cache` on `serve`, `--task <code|query|similarity>` on `embed`, and `batch_truncation` telemetry.
- Zero-leakage `v4` benchmark suite (`bench/v4/`) and multi-task Matryoshka (`128d`/`384d`) INT8 checkpoints (`python-6l-v4`, `rust-6l-v4`, `typescript-6l-v4`, `27.93 MB` each): on `nl_retrieval_memory` (`n=16`), `dense_384` MRR@10 rose `0.3021 -> 0.7552` and `rrf_384` reached `0.8646`; on `nl_retrieval_code` (`n=18`), `rrf_384` reached `1.0000` MRR@10.

## [1.1.7] - 2026-12-16

### Added
- Batched forward pass (`src/model/batch.rs`) and in-process embedding cache (`src/embed_cache.rs`) in `serve` / `bi_encoder`, reducing `bench/` Track A Metal p50 latency to `2.4 ms` (Python) and `0.9 ms` (Rust).
- `v3` INT8 checkpoints (`python-6l-v3`, `rust-6l-v3`, `typescript-6l-v3`; `27.2 MB` each): Rust `S1` reaches `1.000` F1 / `1.000` AUC (`n=60`), Python `S1` `0.995` F1 / `1.000` AUC (`n=200`), and TypeScript `0.995` F1 (`n=200`, `8.7 ms` p50).
- TypeScript/JavaScript extraction & rewrite support (`scripts/generate_rewrites.py`), generic git-history refactor miner (`scripts/mine_git_rewrites.py`), and `v3` benchmark report (`docs/reports/v3-benchmark-report.md`).

### Changed
- Streamlined `README.md` to lead with `v3` benchmark results and moved detailed CLI/`serve`/calibration documentation to `docs/usage.md`.

### Documentation
- Published `v3` INT8 checkpoints to Hugging Face (`DMoreQ/engram-judge-python`, `DMoreQ/engram-judge-rust`, `DMoreQ/engram-judge-typescript` at revision `v3`; retained `v2` as tag `v2` on Python and Rust) and linked the TypeScript Hub repository in `docs/models/typescript-6l.md`.
- Added one-time Hugging Face model-fetch instructions to `README.md` Quick Start and tightened headline benchmark claims (`~350×`–`~900×` p50 latency vs `claude-sonnet-5` / `gemini-3-flash-preview`, `S4` F1 with sample counts).
- Quick Start example replaced with a Track A Rust S1 pair; the previous one-liner pair scores `0.126` (distinct) under v3.
- Added `NOTICE` (crate licenses and `jhu-clsp/ettin-encoder-32m` MIT attribution), `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), and `.github/workflows/ci.yml` (`build-test` on stable Rust; `candle-core 0.11.1` requires a newer Rust on x86_64 for `__cpuid_count`).

### Fixed
- Dataset harness (`bench/scripts/harness.py`, `bench/scripts/build_datasets.py`, `bench/scripts/rewrite_llm.py`): added 2s `SIGALRM` execution timeout, `(Exception, SystemExit)` import guard, `fd`/`path` parameter guard, `repo_base` lookup, and cleaner JSON rewrite prompt.

## [1.1.6] - 2026-12-15

### Added
- `engram/python-6l` v2: 10L `ettin-encoder-32m` teacher -> Block-Influence 6L (`[0, 1, 3, 6, 8, 9]`) -> 1,200-step rank self-distillation with AST alpha-rename dual-view invariance (`27.93 MB` INT8, `124.8 MB` Peak RSS, `t=0.7265`), reaching `1.000` F1 / `1.000` AUC on `bench/` Python `S1` (`n=200`) and `S5` (`n=39`).
- `engram/rust-6l` v2: 10L `ettin-encoder-32m` teacher -> Block-Influence 6L (`[0, 1, 3, 6, 8, 9]`) -> 1,200-step rank self-distillation at `max_len = 1024` (`6,176` train pairs: `3,500` offline Rust `alpha_rename` + callee-aware hard negatives and `474` LLM rewrites; `27.93 MB` INT8, `118.8 MB` Metal Peak RSS, `t=0.538`), reaching `0.966` F1 / `1.000` AUC on `bench/` Rust `S1` (`n=60`), `1.000` F1 / `1.000` AUC on `S5` (`n=13`), and `1.000` MCC on `S4` Hybrid (`n=16`).
- Multi-provider parallel rewrite pipeline (`scripts/generate_rewrites.py`), training notebooks (`notebooks/`), PyTorch-vs-Rust parity gate (`scripts/verify_parity.py`), expanded Rust Dev calibration (`264` pairs), and `408`-pair deterministic `bench/` suite (`2026-12-14b`, `bench/rewrites.lock.jsonl`).

## [1.1.5] - 2026-12-14

### Fixed
- Registry (`src/languages.rs`, `src/run.rs`): a corrupt `index.json` (broken symlink, directory, or oversized file) now fails with exit `1` instead of silently degrading to a bare `python` checkpoint at the registry root; only a missing `index.json` means "bare checkpoint".
- Tokenizer (`src/tokenizer.rs`): clear any `truncation`/`padding` block baked into `tokenizer.json` so `--max-len` is the only length authority (a shipped `max_length: 1024` had silently cost `0.06` Rust S1 AUC); read both `tokenizer.json` (`8 MiB` cap) and `tokenizer_config.json` (`256 KiB` cap) through the symlink-safe regular-file reader so a corrupt checkpoint fails loudly instead of falling back to `encoder/config.json` ids.
- `device-info` (`src/run.rs`): add `effective_threshold` (the value the encoder receives when no `--threshold` override is given) beside the existing `recipe_threshold` (registry threshold, else recipe), and round both keys to the 4 decimals the `languages` output already uses. A bare checkpoint with `--recipe` now reports the recipe number where v1.1.4 reported `null`; consumers outside this repository must not read a non-null `recipe_threshold` as an applied decision threshold.
- CLI (`src/run.rs`): a closed stdout is now an I/O error (exit `6`) instead of a `println!` panic (exit `101`), keeping a dead consumer inside the documented exit-code contract.
- Model loader (`src/model/mod.rs`): validate the INT8 `tok_embeddings` `q8`/`scale` dimensions at load and require one scale per quantised row in `unpack_int8`, failing with expected vs actual shape instead of an opaque reshape failure or reading the wrong row.

### Added
- `serve --max-loaded <N>` (default `2`, `0` rejected with exit `1`) replaces the hard-coded encoder cache bound, and `serve --warmup` preloads the served language and runs one forward pass before reading stdin.
- `tests/e2e_synthetic.rs`: deterministic F16 and per-row INT8 SafeTensors end-to-end suite covering `similarity`, `embed`, and `serve` routing without a Hub download.
- `scripts/quantize.py --verify`: INT8 round-trip `max |delta|` and per-row cosine report, exiting non-zero below a `0.99` cosine or `0.05` per-row relative-error floor and before writing variants.

### Changed
- `serve` answers invalid UTF-8 request lines with `decision: "error"` and keeps the pipe alive instead of substituting `U+FFFD`.
- RoPE tables and cache extracted from `src/model/encoder.rs` into `src/model/rope.rs` (`499` -> `377` LOC, zero behaviour change).
- `scripts/quantize_owl.py` renamed to `scripts/quantize.py`; the legacy `.models/owl` default is gone (`--model` is required).
- Serve protocol tests moved to `tests/serve.rs`, tokenizer loader tests to `tests/tokenizer.rs`.

### Not shipped
- WP-06 (`ChunkedSwa::forward_interior` output merge) was benchmarked and rejected: similarity scores were bit-identical on 252 pairs, but Metal p50 went `66.5 -> 69.5` ms and p95 `107 -> 113` ms. The code was reverted rather than shipped as a regression.
- Investigated and rejected: rounding `similarity.threshold` to 4 decimals (`serde_json` already emits the `f32` shortest round-trip `0.53`).

## [1.1.4] - 2026-12-14

### Fixed
- Registry containment & schema validation (`src/languages.rs`): enforce `schema == 1`, forward-slash relative `dir` containment inside canonicalized root, and persist inferred `default`; include `max_len` in `languages` output.
- `serve` protocol & lifecycle (`src/serve.rs`, `src/run.rs`, `src/bi_encoder.rs`): validate `ServeEnvelope` before loading checkpoints, isolate `recipe_threshold`, share one `DeviceChoice`, bound `Encoders` LRU capacity to `2`, and convert inference errors to `decision: "error"` verdicts.
- Model & I/O safety (`src/config.rs`, `src/model/encoder.rs`, `src/model/attention.rs`, `src/model/mod.rs`, `src/batch.rs`): validate encoder dims/heads, split 2-slot RoPE cache, narrow cached `local_mask`, reject non-finite pooled embeddings, and fix exact-cap `read_bounded`.

### Removed
- Obsolete BigCloneBench/owl scripts (`scripts/eval_owl.py`, `scripts/eval_token_diff.py`, `scripts/fetch_bigclonebench.py`) and legacy `.q4`/`owl-int4` defaults from docs and scripts.

## [1.1.3] - 2026-12-14

### Added
- Rust language checkpoint `engram/rust-6l` (`KD-6L-BI`, INT8, 29.3 MB on disk, `0.9414` `s1_balanced` test AUC, `41.4 ms` p50 Metal at `max_len=2048`, `124.6 MB` Peak RSS), published at `DMoreQ/engram-judge-rust`.
- Per-language `max_len` in `index.json` (`LanguageSpec::max_len`) so `rust` defaults to `2048` and `python` defaults to `512` without explicit CLI `--max-len` overrides.
- Per-layer `layer_types` support in `EncoderConfig::is_global_layer` for non-uniform pruned ModernBERT checkpoints.
- INT8 weight loader (`.q8` + `.scale`) with lazy on-device `TokEmbeddings::Int8` dequantisation (`-47%` disk, `-25%` Peak RSS).

### Changed
- Batched chunked sliding-window SDPA (`src/model/attention.rs`, `BLOCK=128`), grow-to-`max_len` RoPE cache with fused `candle_nn::rotary_emb::rope`, and split GeGLU `gate`/`up` projections (`src/model/encoder.rs`).
- Shipping `engram/python-6l` updated to INT8 (`30.7 MB`, `125.8 MB` Peak RSS, `9.6 ms` p50, `0.9893` AUC).

### Removed
- Legacy `.q4` (INT4) dequantisation path from `src/model/mod.rs`.
- Experimental `scripts/exp/` harness and intermediate study reports.

## [1.1.2] - 2026-12-12

### Added
- Language registry: `--model` now points at a registry root with `index.json` mapping each source
  language to its checkpoint and threshold; `EG_ENGRAM_MODELS` is the new default root and
  `EG_JUDGE_MODEL` still works as a single-checkpoint fallback. A root without `index.json` serves
  as `python`.
- `--language` global flag (env `EG_ENGRAM_LANGUAGE`): picks the checkpoint per call; `serve` also
  accepts `"language"` on each request line and answers an `error` verdict naming the installed
  languages when the requested one is missing.
- `languages` subcommand: prints the installed languages, checkpoints, thresholds and the default.
- Verdicts carry `"language"`; `device-info` reports the language, checkpoint and threshold.

### Changed
- Default model root moves from `~/.engram/judge/model` to `~/.engram/judge/models`.
- Shipping checkpoint is the Python 6-layer model `engram/python-6l` (53.7 MB, Python S1 F1 0.9600,
  p50 21.4 ms) instead of `owl-int4`; the `owl-int4` Hub repository stays as a superseded release.

## [1.1.1] - 2026-11-30

### Changed
- Default `--dtype` to `f16` (halving resident memory) and convert `--device` and `--dtype` to `clap::ValueEnum`.
- Cache RoPE `cos`/`sin` tables once per forward pass instead of recomputing per layer, and decompose `Encoder::load`.
- Rename `LayaModel` to `EncoderModel`, extract `LoadConfig::load_encoder`, and unify NDJSON pair/text DTOs and blank-text validation across `batch`, `run`, and `serve`.
- Enforce zero runtime filesystem writes in `tests/scripts/write_path_check.sh` and clean up `tests/scripts/hygiene_check.sh`.

### Removed
- `bench` subcommand, global `--device-info` flag, `src/bench.rs`, `src/corpus.rs`, `src/cli_out.rs`, `tests/corpus/`, and `docs/bench/` / `docs/reports/`.
- Unused INT8 (`q8`) dequantisation path and legacy Laya config/recipe fields (`temperature`, `max_f1_threshold`, `gray_zone`, `note`, `norm_bias`, `mask_token_id`).

## [1.1.0] - 2026-11-30

### Added
- Persistent NDJSON coprocess (`eg-judge serve --model DIR [--dtype f16|f32]`) supporting both `{"text_a","text_b"}` similarity verdicts and `{"text"}` L2-normalized embeddings in one warm model session.
- `eg-judge embed --stdin` batch mode (1 MiB bounded input, ordered JSON output with `"index"`).
- Deterministic length-tier and distinct-token syntax penalty (`bi_encoder::syntax_factor`) for code similarity scoring.
- `recipe.json` threshold calibration support alongside the `owl-int4` model directory.
- Repository conventions ([AGENTS.md](AGENTS.md)) and updated [model cards](docs/models/python-6l.md) / [README.md](README.md).

### Changed
- Standardized bi-encoder CLI (`similarity`, `embed`, `serve`, `bench`, `device-info`) with `--dtype f16` support on Metal/CPU and shared bounded NDJSON reader (`batch::read_bounded`).
- Deduplicated `bench` command execution so the checkpoint loads once per run.

### Removed
- Sunset the experimental Laya (`noul`) head path, `judge` subcommand, and legacy Laya fixtures/training scripts.
- Removed unused `embedding` field from `SimilarityVerdict`.

## [1.0.1] - 2026-11-14

### Added
- `owl-int4` INT4 group-64 ModernBERT bi-encoder (`similarity`, `embed`, `bench`, `device-info`).
- Initial `similarity --stdin` NDJSON batch support.
