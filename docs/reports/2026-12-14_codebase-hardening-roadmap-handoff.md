# `engram-judge` Implementation Handoff: `v1.1.5` Hardening & Polish

- **Date**: `2026-12-14`
- **Target**: `engram-judge` (`v1.1.5` single micro release)
- **Authorization Notice**: **This handoff authorizes no code edits, training runs, Hub uploads, or git commits on its own.** Execute only the work packages explicitly authorized by the owner.

## TL;DR

`engram-judge` (`v1.1.4`, `13615c7`) passes all 61 existing tests and static security gates, with `3,418` LOC across 17 Rust files. All actionable hardening, Metal/`serve` performance, and tooling cleanups (`WP-01`–`WP-08`) are consolidated into **one single micro version (`v1.1.5`)**, with a mandatory **independent peer-review gate after every step**. External or product-gated items (`WP-09`–`WP-14`) remain in an unversioned **Deferred Backlog**.

---

## 1. Baseline, Dirty-Tree Scope & Evidence Status

### 1.1 Revision & Workspace Resolution

| Item | Value | Notes |
| :--- | :--- | :--- |
| Git root & workspace root | `.` (`Cargo.toml` at repo root) | All paths in this handoff are relative to the repository root |
| Base commit (`HEAD`) | `13615c7` (`chore/release-v1.1.4`) | `main` currently sits behind at `v1.1.0` (`659c043`) |
| Rust toolchain contract | MSRV `1.90`, `edition = "2021"` | `Cargo.lock` locked; dependencies must match `tests/scripts/allowlist.txt` |

### 1.2 Pre-Existing Dirty-Tree Disclosure

The working tree at handoff creation holds an uncommitted documentation consolidation. **Preserve all of these edits** and commit them in their own documentation commit before starting `v1.1.5` code commits:

| Status | Path | Purpose |
| :--- | :--- | :--- |
| Modified | `AGENTS.md` | Added `Docs & Model Reports` layout row |
| Modified | `README.md` | Linked `docs/models/` and playbook; updated `Limits` |
| Modified | `scripts/publish_model.sh` | Removed stale `85 MB` / `MODEL_CARD.md` wording |
| Deleted | `MODEL_CARD.md`, `MODEL_CARD_PYTHON.md`, `MODEL_CARD_RUST.md`, `docs/reports/2026-12-14_python-rust-int8-release-benchmark.md` | Consolidated into `docs/` |
| Untracked | `docs/models/python-6l.md`, `docs/models/rust-6l.md`, `docs/reports/2026-12-14_model-engineering-playbook.md` | Canonical 3-file doc set |

### 1.3 Verified Snapshot & Evidence Classification

Historical verification snapshot at `13615c7` (pre-code-edit; re-run after any Rust change):

- `cargo fmt --all -- --check`: PASS
- `cargo clippy --all-targets -- -D warnings`: PASS
- `cargo test --locked`: PASS (`44` unit tests in `src/lib.rs`, `17` CLI tests in `tests/cli.rs`, `0` doc-tests)
- `bash tests/scripts/allowlist_check.sh Cargo.lock`: PASS
- `bash tests/scripts/write_path_check.sh`: PASS
- `bash tests/scripts/hygiene_check.sh`: PASS

Evidence labels used below:
- **Measured**: `src/model/encoder.rs` = `499` LOC (`wc -l`), `61/61` tests pass, historical Rust S1 AUC drop `0.9420 -> 0.8828` caused by baked-in `tokenizer.json` truncation (`docs/reports/2026-12-14_model-engineering-playbook.md` §6).
- **Static reading**: `src/tokenizer.rs:17-92`, `src/run.rs:209`, `src/model/mod.rs:33-45`, `src/model/attention.rs:116-141`, `src/serve.rs:29,150`.

---

## 2. Non-Negotiable Invariants, Reuse Points & Peer-Review Protocol

### 2.1 Invariants (`AGENTS.md`)

1. **Zero network, zero daemons, zero Python at runtime**: Load weights/tokenizer strictly from local disk (`--model` / `$EG_ENGRAM_MODELS` / `~/.engram/judge/models`).
2. **Zero runtime filesystem writes in `src/`**: Enforced by `tests/scripts/write_path_check.sh` (includes `fs::write`, `File::create`, `OpenOptions`, `create_dir*`, etc.).
3. **Zero `unsafe` & hard `500` LOC cap per `.rs` file**: Enforced by `tests/scripts/hygiene_check.sh` with zero allowlist exceptions.
4. **Zero personal paths, secrets, emojis, or sparklines**: Enforced by `tests/scripts/hygiene_check.sh`.
5. **CLI exit-code contract**: `0` ok, `1` malformed input, `2` clap usage error, `6` model/I/O/device failure (`src/error.rs`).
6. **Comparison report rules (`AGENTS.md` §3)**: Separate Python and Rust columns, exact slice/protocol labels, no pooled hiding, no inferred latency/RAM/disk.

### 2.2 Existing Helpers to Reuse (Do Not Reinvent)

| Helper | Location | Contract / Reuse Scope |
| :--- | :--- | :--- |
| `crate::batch::read_regular_capped` | `src/batch.rs:95` | Symlink-safe (`symlink_metadata`) regular-file bounded UTF-8 reader |
| `crate::run::resolve_threshold` | `src/run.rs:25` | Canonical threshold precedence: `override_t > lang > recipe > DEFAULT_THRESHOLD (0.5)` |
| `crate::model::attention::dense_band_attention` | `src/model/attention.rs:226` | Exact `O(seq^2)` reference for SWA equivalence tests |
| `candle_core::safetensors::save` | `candle-core 0.11` | Available in `tests/` (exempt from `write_path_check.sh`) to write synthetic SafeTensors fixtures into `std::env::temp_dir()` |

### 2.3 Mandatory Independent Peer-Review Protocol (Per Step)

Every work package (`WP-01` through `WP-08`) **must pass an independent peer review before starting `WP-(N+1)`**:

1. **Isolation**: Dispatch a stateless subagent reviewer with **author reasoning stripped**.
2. **Inputs to reviewer**: Provide only (a) `git show <commit>` or the isolated diff, (b) the WP's acceptance criteria and test/gate output, and (c) `AGENTS.md`.
3. **Review skill**: Load the `code-review` skill (`SKILL.md`) for code diffs.
4. **Fix-review bound**: Maximum `2` fix-review cycles per WP. Resolve **all Critical and Important** findings before moving to the next WP. If unresolved after 2 cycles, stop and escalate to the owner.

---

## 3. Work-Package Inventory

| ID | Scope | Target Files | Type | Status | Specialist Reviewer |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `WP-01` | `v1.1.5` | `src/tokenizer.rs` | Correctness / Security | Actionable | Security & Inference Correctness |
| `WP-02` | `v1.1.5` | `src/run.rs`, `tests/cli.rs` | Correctness | Actionable | CLI Contract |
| `WP-03` | `v1.1.5` | `src/model/mod.rs` | Correctness / Validation | Actionable | Systems / Model Loader |
| `WP-04` | `v1.1.5` | `src/model/encoder.rs`, `src/model/rope.rs`, `src/model/mod.rs` | Mechanical Refactor | Actionable | Code Simplification / Rust Module |
| `WP-05` | `v1.1.5` | `tests/e2e_synthetic.rs` | Testing | Actionable | Verification / Testing |
| `WP-06` | `v1.1.5` | `src/model/attention.rs` | Perf (Metal) | Benchmark-Gated | Systems / Rust-Metal |
| `WP-07` | `v1.1.5` | `src/cli.rs`, `src/run.rs`, `src/serve.rs` | Operational / Protocol | Actionable | CLI / Protocol Security |
| `WP-08` | `v1.1.5` | `scripts/quantize_owl.py` -> `scripts/quantize.py`, `README.md`, `docs/` | Tooling Cleanup | Decision-Gated | Python Tooling |
| `WP-09` | Deferred Backlog | `src/model/encoder.rs`, `src/model/attention.rs` | Perf (CPU/Linux) | Deferred | Systems / Rust |
| `WP-10` | Deferred Backlog | `src/model/*`, `src/bi_encoder.rs`, `src/run.rs` | Architecture (Batching) | Deferred | Systems / ML Parity |
| `WP-11` | Deferred Backlog | `src/run.rs` | Contract Change | Deferred / Decision | CLI Contract |
| `WP-12` | Deferred Backlog | `docs/models/`, `index.json` | Model / Data | Deferred (GPU + Data) | ML / Eval Integrity |
| `WP-13` | Deferred Backlog | Optional runtime backend | Architecture | Deferred (Conditional) | Systems / Apple Metal |
| `WP-14` | Deferred Backlog | Git branches (`main`, `chore/release-*`, `backup/*`) | Repo Hygiene | Deferred / Decision | Release Owner |

---

## 4. `v1.1.5` Release Queue (`WP-01` – `WP-08`)

Execute `WP-01` through `WP-08` sequentially. Each package lands as an atomic commit and must clear its **Independent Peer-Review Gate** before advancing. If any verification check fails, **report the failure instead of relaxing thresholds or gates**.

### `WP-01`: Clear Baked-In Tokenizer Truncation/Padding & Cap `tokenizer_config.json`

- **Files**: `src/tokenizer.rs` (`PromptTokenizer::load` L17-48, `SpecialTokens::load` L75-92).
- **Evidence**:
  - Static reading: `PromptTokenizer::load` calls `Tokenizer::from_file(&path)` without clearing embedded `"truncation"` or `"padding"` blocks.
  - Measured history: Baked-in `truncation.max_length: 1024` silently truncated Rust inputs below `--max-len 2048` and dropped test AUC from `0.9420` to `0.8828`.
  - Static reading: `SpecialTokens::load` (`L77`) calls unbounded `std::fs::read_to_string(&path)`, bypassing `read_regular_capped`.
- **Minimal Patch**:
  1. In `PromptTokenizer::load`: change `let inner = ...` to `let mut inner = Tokenizer::from_file(&path)...?;`, then call `inner.with_truncation(None)?;` and `inner.with_padding(None);` (`tokenizers 0.21` verified signatures: `with_truncation(&mut self, ...) -> Result<&mut Self>`, `with_padding(&mut self, ...) -> &mut Self`).
  2. In `SpecialTokens::load`: inspect `std::fs::symlink_metadata(&path)` first; return empty `SpecialTokens` only on `ErrorKind::NotFound` (so broken symlinks fail loudly), and otherwise read via `crate::batch::read_regular_capped(&path, 256 * 1024)` (mapping `Error::Input` to `Error::Model` for model-asset boundary consistency).
- **RED -> GREEN Test (`src/tokenizer.rs` `#[cfg(test)]`)**:
  - **RED**: Write a minimal valid `tokenizer.json` with `"truncation": {"max_length": 4, "strategy": "LongestFirst", "stride": 0, "direction": "Right"}` into `std::env::temp_dir()`; encode a 10-token string with `max_len = 16`. Fails before patch (`len == 4`), passes after (`len == 12` with `[CLS] + 10 + [SEP]`).
  - **Negative control**: Write an oversized (`> 256 KiB`) or symlinked `tokenizer_config.json` and assert `PromptTokenizer::load` returns `Err`.
- **Verify**: `cargo test --locked tokenizer`
- **Commit boundary**: `fix(tokenizer): clear embedded truncation/padding and cap config read`
- **Independent Peer-Review Gate**: Dispatch isolated Security & Inference Correctness reviewer on `git show HEAD` + `WP-01` acceptance criteria (`<= 2` cycles). Do not start `WP-02` until Critical/Important findings are `0`.

### `WP-02`: Fix `device-info` `recipe_threshold` Reporting

- **File**: `src/run.rs` (`device_info` L200-214); test in `tests/cli.rs`.
- **Evidence**: Static reading at `src/run.rs:209` shows `"recipe_threshold": cfg.threshold`, which prints `index.json`'s `language.threshold` and ignores `--recipe` (`cfg.recipe_threshold`).
- **Minimal Patch**:
  - In `device_info(cfg)`: compute `let effective = resolve_threshold(None, cfg.threshold, cfg.recipe_threshold);` and report `"recipe_threshold": cfg.threshold.or(cfg.recipe_threshold)` plus `"effective_threshold": effective` (see Open Decision #1; default preserves `recipe_threshold` key compatibility while surfacing `--recipe` when `index.json` threshold is absent, and adds `effective_threshold`).
- **RED -> GREEN Test (`tests/cli.rs`)**:
  - **RED**: Run `eg-judge device-info --model /nonexistent/eg-judge-model --recipe <temp_recipe.json>` where `temp_recipe.json` contains `{"threshold": 0.61}`. Assert `recipe_threshold == 0.61` and `effective_threshold == 0.61` (fails before patch: `recipe_threshold` is `null`).
- **Verify**: `cargo test --locked --test cli`
- **Commit boundary**: `fix(cli): surface --recipe threshold in device-info`
- **Independent Peer-Review Gate**: Dispatch isolated CLI Contract reviewer on `git show HEAD` + `WP-02` acceptance criteria (`<= 2` cycles). Do not start `WP-03` until Critical/Important findings are `0`.

### `WP-03`: Validate `TokEmbeddings::Int8` Dimensions at Load Time

- **File**: `src/model/mod.rs` (`TokEmbeddings::load` L33-45).
- **Evidence**: Static reading: `weight_pp.get_unchecked_dtype("q8", DType::U8)` and `.reshape((cfg.vocab_size, 1))` do not verify `q8.dims2() == (cfg.vocab_size, cfg.hidden_size)` or `scale.elem_count() == cfg.vocab_size` before returning `Ok`.
- **Minimal Patch**:
  - After loading `q8` and `scale_raw = weight_pp.get_unchecked_dtype("scale", dtype)?`, validate `q8.dims2()? == (cfg.vocab_size, cfg.hidden_size)` and `scale_raw.elem_count() == cfg.vocab_size`; return `Err(candle_core::Error::Msg(...))` with exact expected vs actual shape on mismatch.
- **RED -> GREEN Test (`src/model/mod.rs` `#[cfg(test)]`)**:
  - **RED**: Construct `raw` tensors with `q8` shape `(3, 4)` for `EncoderConfig { vocab_size: 3, hidden_size: 2, .. }` and assert `TokEmbeddings::load` returns `Err` (passes only after patch).
- **Verify**: `cargo test --locked model::tests`
- **Commit boundary**: `fix(model): validate INT8 embedding tensor dimensions at load`
- **Independent Peer-Review Gate**: Dispatch isolated Systems / Model Loader reviewer on `git show HEAD` + `WP-03` acceptance criteria (`<= 2` cycles). Do not start `WP-04` until Critical/Important findings are `0`.

### `WP-04`: Split `src/model/encoder.rs` (`499` -> `< 380` LOC) [Pure Mechanical Refactor]

- **Files**: `src/model/encoder.rs` (`499` LOC) -> new `src/model/rope.rs`, module declaration in `src/model/mod.rs`.
- **Evidence**: Measured `wc -l src/model/encoder.rs` = `499` LOC (`1` line below `hygiene_check.sh` hard failure at `500`).
- **Minimal Patch**:
  - Move `RopeTables`, `RopeCache`, `ROPE_FLOOR`, `resolve_rope_slot`, `rope_tables`, and the 3 RoPE unit tests (`L406-475`) verbatim into `src/model/rope.rs` with zero behavior change.
  - Keep `Attention`, `Mlp`, `EncoderLayer`, and `Encoder` in `src/model/encoder.rs`.
- **Characterization Check**:
  - `wc -l src/model/encoder.rs src/model/rope.rs` -> both `< 380` LOC.
  - `cargo test --locked model::` -> all existing tests pass without modification.
  - `bash tests/scripts/hygiene_check.sh src/model/encoder.rs src/model/rope.rs` -> PASS.
- **Commit boundary**: `refactor(model): extract RoPE cache and tables into src/model/rope.rs` (strictly separate from behavior commits).
- **Independent Peer-Review Gate**: Dispatch isolated Code Simplification / Rust Module reviewer on `git show HEAD` + characterization output (`<= 2` cycles). Do not start `WP-05` until Critical/Important findings are `0`.

### `WP-05`: Add Synthetic SafeTensors E2E Integration Suite (`tests/e2e_synthetic.rs`)

- **File**: new `tests/e2e_synthetic.rs` (keeps `tests/cli.rs` at `385` LOC, safely under `500` LOC).
- **Evidence**: `tests/cli.rs` tests only error/metadata paths; no test exercises the binary end-to-end through `EncoderModel::load`, `TokEmbeddings::Int8`, `BiEncoder::embed`, `BiEncoder::similarity`, and `serve` routing.
- **Implementation**:
  1. Write a deterministic helper in `tests/e2e_synthetic.rs` using `candle_core::safetensors::save` into a PID-scoped `std::env::temp_dir()` subdirectory (cleaned up on drop) to generate a 2-layer tiny ModernBERT (`vocab_size=16, hidden_size=8, num_attention_heads=2, intermediate_size=16, layer_types=["full_attention","sliding_attention"]`), minimal BPE `tokenizer.json`, `encoder/config.json`, `lazy.json`, and `index.json` with two languages (`python`, `rust`).
  2. Generate both an F16 checkpoint and a per-row INT8 (`.q8` + `.scale`) checkpoint from the same weights.
  3. Run `env!("CARGO_BIN_EXE_eg-judge")` with `--device cpu` and verify:
     - `similarity` single + `--stdin` (valid JSON, `decision`, `similarity`, `index` on multi-item batch).
     - `embed` single + `--stdin` (`dim == 8`, L2 norm within `1e-4` of `1.0`).
     - `serve` multi-line session (`python` embed, `rust` similarity, malformed line `decision: "error"` recovery, unknown language `decision: "error"` recovery, EOF exit `0`).
     - F16 vs INT8 cosine similarity on identical input >= `0.99`.
- **Verify**: `cargo test --locked --test e2e_synthetic`
- **Commit boundary**: `test(e2e): add synthetic F16 and INT8 SafeTensors integration suite`
- **Independent Peer-Review Gate**: Dispatch isolated Verification / Testing reviewer on `git show HEAD` + `WP-05` acceptance criteria (`<= 2` cycles). Do not start `WP-06` until Critical/Important findings are `0`.

### `WP-06`: Vectorize `ChunkedSwa::forward_interior` Output Merge

- **File**: `src/model/attention.rs:116-141`.
- **Evidence**: Static reading: `forward_interior` loops `narrow(0, index, 1)?.contiguous()?` per block and pushes into `outs` for a later `Tensor::cat`, even though `partition_blocks` emits `interior` offsets as one contiguous run `[block, block * (1 + k))`.
- **Minimal Patch**: Replace the per-block `narrow` + `push` loop with `out.transpose(0, 1)?.reshape((1, self.heads, interior.len() * self.block, head_dim))?` pushed once at `offset = interior[0]`.
- **Benchmark Gate (`AGENTS.md` §3)**: Run `chunked_matches_dense_band` (F32) and `chunked_matches_dense_band_f16` (F16) on Metal, then benchmark `s1_balanced` (`n=252`, Metal, `max_len=2048`) before/after. Commit only if `|delta AUC| == 0.0000` and p50/p95 is neutral or improved.
- **Verify**: `cargo test --locked model::attention`
- **Commit boundary**: `perf(attention): coalesce ChunkedSwa interior block merge`
- **Independent Peer-Review Gate**: Dispatch isolated Systems / Rust-Metal reviewer on `git show HEAD` + Metal test & benchmark numbers (`<= 2` cycles). Do not start `WP-07` until Critical/Important findings are `0`.

### `WP-07`: `serve` Operational Controls & Strict UTF-8

- **Files**: `src/cli.rs`, `src/run.rs`, `src/serve.rs`.
- **Evidence**: Static reading: `MAX_LOADED_ENCODERS` (`src/serve.rs:29`) is hard-coded to `2`; `serve` has no `--warmup` option for cold Metal compilation (`~9 s`); `src/serve.rs:150` uses `String::from_utf8_lossy(&raw)`, silently corrupting invalid UTF-8 with `U+FFFD`.
- **Minimal Patch**:
  1. Add `--max-loaded <N>` (default `2`, reject `0` with exit `1`) replacing const `MAX_LOADED_ENCODERS`.
  2. Add `--warmup` flag to `serve`: preload the default/CLI language and execute one minimal forward pass before reading stdin.
  3. Replace `String::from_utf8_lossy(&raw)` with `std::str::from_utf8(&raw)`, returning `decision: "error"` on invalid UTF-8.
- **RED -> GREEN Tests**:
  - `serve --max-loaded 0` exits `1`; invalid UTF-8 line in `serve` returns `{"decision":"error",...}` without terminating the pipe; synthetic `--warmup` test completes cleanly.
- **Verify**: `cargo test --locked serve && cargo test --locked --test cli`
- **Commit boundary**: `feat(serve): add --max-loaded, --warmup, and strict UTF-8 line check`
- **Independent Peer-Review Gate**: Dispatch isolated CLI / Protocol Security reviewer on `git show HEAD` + `WP-07` acceptance criteria (`<= 2` cycles). Do not start `WP-08` until Critical/Important findings are `0`.

### `WP-08`: Rename & Harden Quantization Script (Decision-Gated)

- **Files**: `scripts/quantize_owl.py` -> `scripts/quantize.py`, `README.md`, `docs/models/rust-6l.md`, `docs/reports/2026-12-14_model-engineering-playbook.md`.
- **Minimal Patch**: Remove legacy `.models/owl` default and unused `GROUP = 64` constant (or document divisibility explicitly), add `--verify` flag computing max abs delta and per-row cosine after INT8 round-trip, and update doc references.
- **Verify**: `python3 -m py_compile scripts/quantize.py` + `bash tests/scripts/hygiene_check.sh`
- **Commit boundary**: `chore(scripts): rename quantize_owl.py to quantize.py and add --verify`
- **Independent Peer-Review Gate**: Dispatch isolated Python Tooling reviewer on `git show HEAD` + `WP-08` verification (`<= 2` cycles).

---

## 5. Deferred Backlog (Unversioned, Not Authorized Yet)

| ID | Item | Blocker / Decision Needed |
| :--- | :--- | :--- |
| `WP-09` | CPU `ChunkedSwa` fallback (`src/model/encoder.rs:178-183`) | Benchmark CPU `O(seq * radius)` vs dense at `seq = 2048` on Linux/macOS |
| `WP-10` | Micro-batching (`batch=2` `similarity`, padded `embed --stdin`) | Requires padding mask across `Encoder`, `Attention`, `ChunkedSwa`, and mean pooling |
| `WP-11` | Bare-checkpoint `<dir>/recipe.json` auto-load (`src/run.rs`) | Alters documented threshold precedence (`AGENTS.md` / `README.md`) |
| `WP-12` | Language #3+ onboarding (TypeScript/JavaScript, Go) | Requires GPU compute + MIT/Apache-2.0 datasets (`playbook` §7) |
| `WP-13` | Optional MLX backend (`1.54×`, `25.8 ms` measured ceiling) | Only if `41.4 ms` becomes a measured bottleneck in `eg mcp` |
| `WP-14` | Git branch cleanup (`main` merge, `chore/release-*`, `backup/*`) | Owner approval on tag/delete policy |

---

## 6. Evaluation & Final Quality Gates

After `WP-08` completes, bump `Cargo.toml` version to `1.1.5`, update `CHANGELOG.md` `[1.1.5]`, run a **Principal-Level Boundary Review** (auditing `src/` write-path invariants, CLI exit codes `0`/`1`/`2`/`6`, and JSON wire schema compatibility), and run the full `AGENTS.md` §4 gate suite:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
bash tests/scripts/allowlist_check.sh Cargo.lock
bash tests/scripts/write_path_check.sh
bash tests/scripts/hygiene_check.sh
```

---

## 7. Open Decisions

| # | Decision | Options | Default if Unanswered |
| :--- | :--- | :--- | :--- |
| 1 | `device-info` JSON field when `--recipe` is passed (`WP-02`) | (a) Keep `"recipe_threshold": cfg.threshold.or(cfg.recipe_threshold)` + add `"effective_threshold"`; (b) Change `"recipe_threshold"` strictly to `cfg.recipe_threshold` and add `"threshold"` | Option (a) — preserves existing callers while fixing `--recipe` visibility |
| 2 | Bare-checkpoint `<dir>/recipe.json` auto-load (`WP-11`) | (a) Keep in Deferred Backlog; (b) Pull into `v1.1.5` | Option (a) — keep in Deferred Backlog |
| 3 | `scripts/quantize_owl.py` rename (`WP-08`) | (a) Include in `v1.1.5`; (b) Keep existing filename | Option (a) — include in `v1.1.5` |
| 4 | Local branch cleanup (`WP-14`) | (a) Merge `v1.1.5` to `main`, tag `backup/engram-judge-pre-rewrite`, delete merged `chore/*` & `backup/*`; (b) Keep all branches | Option (a) after `v1.1.5` passes all gates |

---

## 8. Copy-Ready Implementation Prompt (`v1.1.5` Single Micro Release)

```text
Implement the v1.1.5 release queue (WP-01 through WP-08) in engram-judge strictly following
docs/reports/2026-12-14_codebase-hardening-roadmap-handoff.md and AGENTS.md.

Rules:
1. Preserve all pre-existing dirty documentation changes in the workspace; commit them first as a
   separate docs commit before starting WP-01.
2. Execute ONLY WP-01 through WP-08 under one micro version (v1.1.5). Do NOT touch the Deferred
   Backlog (WP-09..WP-14).
3. Keep WP-04 (extracting src/model/rope.rs from src/model/encoder.rs) strictly mechanical in its
   own commit with zero behavior changes.
4. For each WP, write the RED test first (or characterization check for WP-04), confirm failure,
   apply the minimal patch, confirm GREEN, and commit atomically.
5. Mandatory Independent Peer-Review Gate after EVERY WP:
   After committing WP-N and before starting WP-(N+1), dispatch a stateless reviewer subagent with
   the code-review skill, feeding ONLY the isolated commit diff, the WP acceptance criteria, and
   AGENTS.md (strip author reasoning). Max 2 fix-review cycles per WP; resolve all Critical and
   Important findings before advancing.
6. After WP-08 passes peer review, bump Cargo.toml to 1.1.5, update CHANGELOG.md [1.1.5], run a
   principal-level boundary review, and run all 6 gates in AGENTS.md §4:
   cargo fmt --all -- --check
   cargo clippy --all-targets -- -D warnings
   cargo test --locked
   bash tests/scripts/allowlist_check.sh Cargo.lock
   bash tests/scripts/write_path_check.sh
   bash tests/scripts/hygiene_check.sh
   If any check fails, report the failure verbatim instead of relaxing gates.

Return: commit hashes, per-WP independent peer-review verdicts, files modified/created, and exact
test/gate outputs.
```

---

## 9. Execution Record (`v1.1.5`, `2026-12-14`)

Baseline `13615c7` (v1.1.4) -> `4f90320` (v1.1.5): 23 commits, version bump at `93205d0`, review fixes through `4f90320`. Queue `WP-01`..`WP-08` executed; `WP-06` was benchmark-gated and rejected.

| WP | Commit | Outcome | Verification |
| :--- | :--- | :--- | :--- |
| docs | `d9935ae` | Pre-existing doc consolidation committed first, as required | `git status` clean before `WP-01` |
| `WP-01` | `119f591`, `758b6fc` | Embedded `truncation`/`padding` cleared; `tokenizer_config.json` read via `read_regular_capped`, errors mapped to `Error::Model` | `cargo test --locked --test tokenizer` -> 5 passed; reverting the patch -> 3 failed (`12 != 6` ids, `exceeds`, `regular file`) |
| `WP-02` | `17c9ac2`, `d589411` | `device-info` reports `recipe_threshold` (registry-or-recipe) plus `effective_threshold`, both rounded to 4 decimals via `languages::round_threshold`; Open Decision #1 option (a) | `--test cli device_info` -> 2 passed; parent commit prints `recipe_threshold: null` |
| `WP-03` | `fe5fa55`, `9f812a2` | INT8 `q8`/`scale` dims validated at load with expected vs actual shape; tests folded into `model::tests` | `cargo test --locked model::tests` -> 10 passed; guard removed -> 2 failed |
| `WP-04` | `bbbe6db`, `8bbe6a5` | RoPE moved verbatim to `src/model/rope.rs`; module stays private (`mod rope;`) | `encoder.rs` `499` -> `377` LOC, `rope.rs` `131`; `cargo test --locked model::` -> 16 passed, no test logic changed |
| `WP-05` | `239566f`, `b5c370d` | `tests/e2e_synthetic.rs` (456 LOC at commit, 488 after the serve cases): deterministic F16 + per-row INT8 checkpoints, `similarity`/`embed`/`serve` end-to-end | `cargo test --locked --test e2e_synthetic` -> 5 passed |
| `WP-06` | not committed | **Rejected by the benchmark gate.** | 252 pairs, Metal, `--max-len 2048`: similarities bit-identical (`max \\|delta\\| = 0.0`), but p50 `66.6 -> 69.5` ms and p95 `107.2 -> 113.0` ms. Dropping only the per-block `contiguous()` was neutral (`66.5` vs `66.5` ms) with no gain, so `src/model/attention.rs` ships unchanged. |
| `WP-07` | `9c0c66e`, `080e045`, `59f2a70`, `669aaca` | `serve --max-loaded` (default 2, `0` -> exit 1), `--warmup`, strict UTF-8 lines; serve tests split into `tests/serve.rs` to stay under the 500-LOC cap | `--test serve` -> 4 passed, `--test e2e_synthetic` -> 5 passed, `src/serve.rs` LRU/admit unit tests -> 3 passed (deleting the eviction call or the bound fails one); reverting `src/{cli,run,serve}.rs` -> 3 serve tests failed |
| `WP-08` | `62ca373`, `345baa4` | `scripts/quantize.py` (renamed), `.models/owl` default dropped, `GROUP` documented, `--verify` round-trip in the runtime dtype with `0.99` cosine and `0.05` relative floors | `python3 -m py_compile scripts/quantize.py` PASS; torch is absent locally, so `--verify` was not executed against a real checkpoint |
| release | `93205d0` | `1.1.5` version bump, `CHANGELOG` `[1.1.5]`, `AGENTS.md`/`README` layout rows | see gates below |

### 9.1 Final gate suite

```text
cargo fmt --all -- --check                      PASS
cargo clippy --all-targets -- -D warnings       PASS
cargo test --locked                             50 lib + 18 cli + 5 e2e + 4 serve + 5 tokenizer = 82 passed, 0 failed
bash tests/scripts/allowlist_check.sh Cargo.lock PASS
bash tests/scripts/write_path_check.sh          PASS
bash tests/scripts/hygiene_check.sh             PASS
```

Observed exit codes on the release binary: `0` (ok), `1` (malformed input and `serve --max-loaded 0`), `2` (clap usage), `6` (missing checkpoint).

### 9.2 Deviations from the plan

1. **`WP-01`/`WP-02` test location.** `tests/scripts/write_path_check.sh` scans every `src/**/*.rs` line for filesystem-write primitives without a `cfg(test)` exemption, so temp-fixture tests cannot live in `src/`. `WP-01` tests ship in `tests/tokenizer.rs` (public API only).
2. **Peer-review cadence.** Reviews were dispatched per package on the committed diff; independent file sets were reviewed in parallel instead of strictly serializing, and every Critical/Important finding was resolved before the release commit (`758b6fc`, `d589411`, `9f812a2`, `8bbe6a5`). `WP-06` review was replaced by its own benchmark gate.
3. **`WP-05` file size.** The synthetic suite is `456` LOC in one file, so `tests/cli.rs` stayed at `430` and serve cases moved to `tests/serve.rs`.

### 9.3 Peer-review verdicts

| Package | Reviewer lens | Verdict | Resolution |
| :--- | :--- | :--- | :--- |
| Pre-existing docs | - | n/a | Committed as `d9935ae` before any code change |
| `WP-01` | Security & inference correctness | REQUEST CHANGES -> **APPROVE** | Important (`padding` clear unverified) fixed in `758b6fc`; broken-symlink and `Error::Model` assertions added |
| `WP-02` | CLI contract | REQUEST CHANGES -> **APPROVE** | Registry-precedence test and 4-decimal rounding added in `d589411`; misleading comment fixed in `3f58e46` |
| `WP-03` | Systems / model loader | **APPROVE** | Advisory minors folded into `9f812a2` |
| `WP-04` | Code simplification / Rust module | REQUEST CHANGES -> **APPROVE** | `pub mod rope` narrowed to `mod rope` in `8bbe6a5`; no missing comment existed |
| `WP-05` | Verification / testing | **APPROVE** | Minor discrimination gaps closed in `b5c370d` |
| `WP-06` | Systems / Rust-Metal | replaced by its benchmark gate | Rejected: similarity-identical, latency regressed |
| `WP-07` | CLI / protocol security | REQUEST CHANGES -> fixed | Important (non-discriminating eviction test) closed by extracting `serve::Lru` and unit-testing the bound in `59f2a70` |
| `WP-08` | Python tooling | REQUEST CHANGES -> fixed | `--verify` now re-reads the emitted U8 bytes in F16 and gates on cosine plus relative delta; playbook invocation made runnable (`345baa4`) |
| Release | Principal boundary review | **RELEASE APPROVED** | Write-path, exit-code, and wire-schema boundaries hold |

### 9.4 Follow-ups for `v1.1.6` (not in this release)

1. **Consumer check (owner)**: `eg mcp` lives outside this repository. Confirm it does not read a non-null `recipe_threshold` as an applied decision threshold; for a bare checkpoint with `--recipe` the value changed from `null` to the recipe number (Open Decision #1 option (a)).
2. `src/languages.rs:83` / `src/run.rs:236` still treat a broken `index.json` symlink as "no registry" (`Path::exists`), the anti-pattern `WP-01` removed for `tokenizer_config.json`.
3. `Tokenizer::from_file` for `tokenizer.json` remains unbounded and symlink-following while `tokenizer_config.json` is capped at 256 KiB.
4. `src/model/mod.rs` `unpack_int8` does not validate `scale.elem_count()` against the row count, unlike the new embedding guard.
5. `tests/e2e_synthetic.rs` sits at 488/500 LOC; split the fixture into a shared module before adding another case.
6. `--max-loaded 0` exits `1` as specified, though a flag-value error would normally be exit `2`.

### 9.5 `v1.1.6` hardening pass (`a24f4d0`..`HEAD`)

Four boundary defects from the `v1.1.5` review, each with a test that fails on the parent commit. §9.4 items 2-4 are fixed here.

| Commit | Fix | Failure on the parent |
| :--- | :--- | :--- |
| `a24f4d0` | Corrupt `index.json` (broken symlink, directory, oversized) fails with exit `1` instead of serving the registry root as a bare `python` checkpoint | `tests/cli.rs::registry_index_must_be_a_regular_file` exits `0` on a broken symlink |
| `84bf8c1` | `tokenizer.json` goes through the symlink-safe 8 MiB-capped regular-file reader before parsing | `tests/tokenizer.rs::load_rejects_a_directory_or_symlinked_tokenizer_json` fails on the message |
| `b3871a1` | `unpack_int8` requires exactly one scale per quantised row and names both sides | `model::tests::q8_with_the_wrong_scale_count_names_both_sides` fails |
| `57f4e2f` | A closed stdout is `Error::Io` (exit `6`) instead of a `println!` panic (exit `101`) | pipeline `similarity --stdin \| head -1` on 250 pairs: producer exit `101`, now `6` |

**Latency (Metal, `rust-6l`, 252 pairs, `--max-len 2048`, three alternating runs):** similarity values `max |delta| = 0.0`, zero decision changes, one threshold value (`0.53`); p50 old/new `86.70/86.65`, `86.45/86.45`, `86.65/86.65` ms; p95 `112.00/112.40`, `111.80/111.40`, `111.70/112.10` ms.

**Cold start (30 alternating runs, model load plus one pair):** p50 `84.2 -> 84.4` ms (`+0.2 ms`, `0.2%`), p90 `88.0 -> 86.3` ms.

**Investigated and rejected:** rounding `similarity.threshold` to 4 decimals. `serde_json` already emits the `f32` shortest round-trip, so both `1.1.5` and `1.1.6` print `0.53`; the change would have been churn with a wire-type risk.

Gate suite on `1.1.6`: fmt, clippy, `51` lib + `19` cli + `5` e2e + `4` serve + `6` tokenizer = `85` tests, allowlist, write-path, hygiene — all PASS.
