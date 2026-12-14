# Python v2 ablation and calibration: measured arms on the frozen `bench/` suite

- **Date**: `2026-12-14`
- **Baseline**: `engram-judge` `v1.1.5`, `HEAD` `7e4e107`
- **Protocol**: `P1` (raw code, bi-encoder only) and `P1 + single-site AST veto`; frozen suite revision `2026-12-14b`, **`400` pairs** (`python` `311`, `rust` `89`), INT8 checkpoints, Apple M3 Metal `f16`
- **Suite identity**: `python` `347a74192f3cc2c4…`, `rust` `a4faf412b60a9d4c…` (`bench/datasets/SUITE.md`)
- **Measured**: `B0`, `B1`, `B2`, `Opt-0`. **Not measured**: `Opt-1` .. `Opt-6` (see §8)

## 1. Headline

| Question | Answer |
| :--- | :--- |
| Threshold recalibration alone (Python) | `S1` F1 `0.621 -> 0.702` (`+8.12 pp`, CI `[+2.95, +13.35]`, `p < 1e-04`). AUC flat at `0.719`: a boundary gain, not a representation gain. |
| Threshold recalibration alone (Rust) | `0.789 -> 0.800` (`+1.05 pp`, `p = 1.0`). Not significant. |
| Upgraded `S4` AST veto | Fires on `40/40` Python and `14/14` Rust mutants, `0` false vetoes on `226` non-mutant pairs. `S4` MCC: Python `0.302 -> 0.951`, Rust `0.000 -> 1.000`. |
| Offline-only retrain (`Opt-0`) | Near-miss and boilerplate improve sharply (`S4` AUC `0.599 -> 0.885`, `S5` F1 `0.667 -> 0.889`), but `S1` **regresses** (`F1 0.621 -> 0.544`, `AUC 0.719 -> 0.644`, `p = 0.0037`). Not shippable. |
| Ship gate | **Not met.** Python `S1` AUC `0.719` (need `0.94`), Python `S1` F1 `0.702` (need `0.88`), Rust `S1` F1 `0.800` (need `0.92`). Latency, RAM and disk pass. |

## 2. Frozen-suite results (`400` pairs, INT8, Metal `f16`)

Python and Rust are separate columns; every cell names its slice.

| Arm / Protocol | Python `S1` F1 (AUC) | Python `S4` F1 / AUC (MCC) | Python `S5` F1 (AUC) | Rust `S1` F1 (AUC) | Rust `S4` F1 / AUC (MCC) | Rust `S5` F1 (AUC) | p50 (p95) ms | Peak RSS (MB) | Disk (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` — `v1.1.5`, `P1`, `t=0.52/0.53` | 0.621 (0.719) | 0.709 / 0.599 (0.302) | 0.667 (0.891) | 0.789 (0.991) | 0.545 / 0.217 (0.000) | 0.625 (1.000) | P 6.0 (19.8) / R 4.7 (10.8) | 125.2 | 30.74 |
| `B1` — `P1`, dev `t=0.754/0.5545` | 0.702 (0.719) | 0.717 / 0.599 (0.329) | 0.783 (0.891) | 0.800 (0.991) | 0.545 / 0.217 (0.000) | 0.625 (1.000) | P 6.0 (19.3) / R 4.8 (10.8) | 125.2 | 30.74 |
| `B2` — `P1` + veto, dev `t` | 0.702 (0.719) | 0.974 / 0.599 (**0.951**) | 0.783 (0.891) | 0.800 (0.991) | 1.000 / 0.217 (**1.000**) | 0.625 (1.000) | P 6.0 (19.4) / R 4.8 (10.8) | 125.2 | 30.74 |
| `Opt-0` — `py-v2-raw-512` `P1`, `t=0.7455/0.53` | 0.544 (0.644) | 0.809 / 0.885 (0.603) | 0.889 (0.949) | 0.789 (0.991) | 0.545 / 0.217 (0.000) | 0.625 (1.000) | P 6.0 (19.0) / R 4.7 (10.8) | 125.2 | 29.28 |
| `Opt-0` + veto, `t=0.7455/0.53` | 0.544 (0.644) | 0.919 / 0.885 (**0.860**) | 0.889 (0.949) | 0.789 (0.991) | 1.000 / 0.217 (**1.000**) | 0.625 (1.000) | P 6.0 (19.5) / R 4.9 (10.8) | 125.2 | 29.28 |
| `Opt-1` .. `Opt-5` | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| `Opt-6` (`engram` late fusion) | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured |

Notes:

- `Peak RSS` is one `eg-judge similarity --stdin` batch per language (`/usr/bin/time -l`): Python `125,157,376` bytes, Rust `124,600,320` bytes.
- `Disk` is the INT8 checkpoint directory: `python-6l` `30.74 MB`, `python-6l-v2` `29.28 MB`, `rust-6l` `29.28 MB` (decimal MB).
- The veto changes decisions, never scores: `S4` AUC is invariant across `B1`/`B2`. Judge `S4` by F1/MCC under the hybrid protocol.
- `Opt-0` is `python-6l` v2 only; Rust keeps the v1 weights and threshold, so Rust rows repeat `B0`/`B1` by construction.

## 3. Paired deltas (bootstrap `3,000` resamples, exact McNemar)

| Comparison | Slice | `n` | F1 `B0 -> arm` | delta pp (95% CI) | Correct-only (B0 / arm) | `p` |
| :--- | :--- | ---: | :--- | ---: | :--- | ---: |
| `B1` vs `B0`, Python | `S1` | 192 | 0.621 -> 0.702 | +8.12 `[+2.95, +13.35]` | 10 / 49 | `<1e-04` |
| `B1` vs `B0`, Python | `S5` | 39 | 0.667 -> 0.783 | +11.59 `[+4.33, +20.73]` | 0 / 8 | `0.0078` |
| `B1` vs `B0`, Rust | `S1` | 60 | 0.789 -> 0.800 | +1.05 `[+0.00, +3.38]` | 0 / 1 | `1.0` |
| `B2` vs `B0`, Python | `S4` | 80 | 0.709 -> 0.974 | +26.53 `[+17.18, +36.97]` | 1 / 31 | `<1e-04` |
| `B2` vs `B0`, Rust | `S4` | 16 | 0.545 -> 1.000 | +45.45 `[+23.08, +77.78]` | 0 / 10 | `0.0020` |
| `Opt-0` vs `B0`, Python | `S1` | 192 | 0.621 -> 0.544 | **−7.70** `[−18.50, +3.00]` | 45 / 78 | `0.0037` |
| `Opt-0`+veto vs `B0`, Python | `S4` | 80 | 0.709 -> 0.919 | +20.98 `[+9.62, +32.92]` | 6 / 32 | `2.4e-05` |
| `Opt-0` vs `B0`, Python | `S5` | 39 | 0.667 -> 0.889 | +22.22 `[+7.79, +38.14]` | 2 / 16 | `0.0013` |

## 4. Calibration

The Dev-Calibration set is repository-disjoint from the frozen suite (`pallets/click`, `python-attrs/attrs`, `pallets/itsdangerous`, `rust-lang/regex`, `tokio-rs/bytes`, `serde-rs/serde`, `hyperium/http`, `rust-lang/log`), pinned in `bench/dev/corpora.json`.

| Check | Python | Rust |
| :--- | ---: | ---: |
| Dev pairs (`S1` / `S4` / `S5`) | 158 (38 / 80 / 40) | 50 (10 / 30 / 10) |
| `repo` / `raw` / `normalized` collisions vs `bench/` | 0 / 0 / 0 | 0 / 0 / 0 |
| `S1` length-only AUC | 0.4958 | 0.5000 |
| `v1` fitted `t` (`S1`+`S5` only) | 0.754, dev balanced F1 0.819 | 0.5545, dev balanced F1 1.000 (`n=20`) |
| `v2` (`Opt-0`) fitted `t` | 0.7455, dev balanced F1 **0.9615** (MCC 0.923) | not measured (weights unchanged) |

`S4` is excluded from the threshold fit by design: single-site mutants are near-duplicates by construction, so any threshold that rejects them also rejects ordinary `S1` positives. `S4` belongs to the veto.

The Rust dev slice has only `20` non-`S4` pairs and separates perfectly at `0.5545`, far below the `0.69` the frozen suite would need. That is a data problem: dev Rust hard negatives top out below `0.5545` while frozen-suite Rust negatives reach `0.68`.

## 5. `Opt-0` training run

| Item | Value |
| :--- | :--- |
| Teacher | `jhu-clsp/ettin-encoder-32m`, 10 layers, `31.9M` params, hidden `384` |
| Student | first 6 teacher blocks, `26.9M` trainable params, mean pooling, no head |
| Objective | teacher cosine distillation (`w=0.5`) + InfoNCE over duplicate pairs (`T=0.05`) + `relu(cos − 0.1)` on distinct pairs |
| Data | `746` offline pairs (188 `S1`, 400 `S4`, 158 `S5`), `672` train / `74` holdout |
| Hardware | Colab `T4`, 30 epochs, batch `32`, `max_len 512`, `lr 1e-4`, `fp16` AMP, 4.0 min wall, `0.54 GB` VRAM |
| Internal convergence | holdout separation `+0.073 -> +0.61`, threshold-accuracy `0.568 -> 0.878..0.932` |
| Quantisation | `scripts/quantize.py --verify` PASS: max `|delta|` `0.00492`, worst relative `0.0047`, min row cosine `0.99938` (floors `0.99` / `0.05`) |
| Export | `38` tensors, key set identical to `python-6l` (`embeddings.*`, `layers.{0..5}.*`, `final_norm.*`), `6` layers, `layer_types` `[full, sliding, sliding] × 2` |

The trained encoder is a clear improvement on the near-miss and boilerplate slices and a clear regression on the semantic-rewrite slice. The likely cause is objective imbalance: the margin term dominates late training (`loss 0.83`, of which margin `0.60`) and the `S1` distribution in the offline corpus (natural refactors only, no cross-family rewrites) is narrower than the frozen `S1` slice, which carries `96` same-repo hard negatives. `Opt-1` (agent rewrites) is the arm that is supposed to close that gap.

## 6. Ship gate verdict (no gate relaxation)

| Gate | Requirement | Measured | Verdict |
| :--- | :--- | :--- | :--- |
| Python `S1` AUC (`P1`, INT8) | `>= 0.94` | 0.719 (`B0`/`B1`/`B2`), 0.644 (`Opt-0`) | **FAIL** |
| Python `S1` F1 (`P1`, INT8) | `>= 0.88` | 0.702 (`B1`/`B2`), 0.544 (`Opt-0`) | **FAIL** |
| Python p50, Metal, `max_len=512` | `<= 12 ms` | 6.0 ms | PASS |
| Python Peak RSS | `<= 135 MB` | 125.2 MB | PASS |
| Python disk | `<= 32 MB` | 30.74 MB (`v1`), 29.28 MB (`v2`) | PASS |
| Rust `S1` F1 (recalibrated) | `>= 0.92` | 0.800 | **FAIL** |
| Rust `S1` AUC / `S5` AUC | `0.985` / `1.000` | 0.991 / 1.000 | PASS |
| `S4` MCC, hybrid, both languages | `> 0.70` | Python 0.951, Rust 1.000 | PASS |

## 7. Findings that change the plan

1. **The frozen suite was rebuilt; earlier `312`-pair numbers are retracted.** The directory was overwritten by a mis-scoped build and could not be reproduced: the in-repo default plan (`s1=60`) does not match the plan that produced the `219`-pair Python file, and the current harvest (`__main__.py` exclusion, `SystemExit` handling) yields a different source set. The suite is now pinned by `bench/suite_plan.json`, rebuilt deterministically from the cached rewrites, and identified by hash (`bench/datasets/SUITE.md`). Every arm in this report is measured on that one suite.
2. **`S4` labels are sound.** All `80` Python `S4` rows re-verified executably (`40` mutants diverge, `40` controls equivalent, label↔subgroup agreement `80/80`); Rust `S4` is static-audited only because the build does not persist the parameter and return types a recompile needs. The old `MCC = 0.000` was score clustering, not label mapping.
3. **The previous veto was blind, not weak.** Zero decision changes on the old snapshot: `is`/`is not`/`in`/`not in` were missing, redundant parentheses from `ast.unparse` counted as changes, and Rust had no identifier normalisation. Fixed; coverage is now `100%` on `S4`, `0` false vetoes on `226` non-mutant pairs, and the check runs without `openai` installed.
4. **Rust `S4` AUC `0.217` is below chance.** The encoder inverts the near-miss ordering on Rust mutants; the veto fixes decisions while the score stays unusable for ranking. A Rust fine-tune should follow Python v2.
5. **Dev Rust is too small to place a threshold.** `20` non-`S4` pairs, perfect separation at `0.5545`. Threshold fitting needs harder and more numerous dev negatives, not a wider sweep.
6. **Three generator bugs were blocking corpus builds.** `ensure_corpus` sent a doubled `git` token (no corpus could ever be cloned), `__main__.py` modules ran their CLI on import, and probing a function that calls `sys.exit` killed the build. All fixed.

## 8. Blocked work

| Item | Blocker |
| :--- | :--- |
| `Opt-1` (`py-v2-hybrid-512`) | Needs `~2k-5k` agent rewrites through the Kaggle proxy: owner-confirmed spend cap and `KAGGLE_ENV_PATH`. Offline `Opt-0` does not cover this arm. |
| `Opt-2` .. `Opt-5` | Depend on `Opt-1` (dual-view, header, `1024`). |
| `Opt-6` | Depends on the winning arm. |

`WP-05` GPU runs are no longer blocked by VM ownership: all six profiles authenticate and no `s26-*` session is live. The remaining blocker is proxy budget, not compute.

## 9. Reproduction

```sh
# Frozen suite (deterministic; cached rewrites, no API calls)
python3 bench/scripts/build_datasets.py --overwrite --plan-file bench/suite_plan.json --max-llm-calls 0

# WP-01
python3 bench/scripts/test_veto.py
bench/.venv/bin/python bench/scripts/audit_s4.py
bench/.venv/bin/python bench/scripts/run_judge_bench.py \
  --datasets bench/datasets/python_all.jsonl bench/datasets/rust_all.jsonl \
  --arm eg-judge-metal --device metal --out bench/results/arm-metal.jsonl
bench/.venv/bin/python bench/scripts/run_judge_bench.py \
  --datasets bench/datasets/python_all.jsonl bench/datasets/rust_all.jsonl \
  --arm hybrid --device metal --out bench/results/arm-hybrid.jsonl

# WP-02
bench/.venv/bin/python bench/scripts/build_datasets.py --corpora-file bench/dev/corpora.json \
  --plan-file bench/dev/plan.json --datasets-dir bench/dev/datasets --corpus-root bench/.corpus --max-llm-calls 0
bench/.venv/bin/python bench/scripts/leakage_check.py --candidate bench/dev/datasets
bench/.venv/bin/python bench/scripts/run_judge_bench.py \
  --datasets bench/dev/datasets/python_all.jsonl bench/dev/datasets/rust_all.jsonl \
  --arm eg-judge-metal --device metal --out bench/dev/results/arm-metal.jsonl
bench/.venv/bin/python bench/scripts/fit_threshold.py --results bench/dev/results/arm-metal.jsonl \
  --exclude-slices s4_near_miss --out bench/dev/thresholds.json

# B1 / B2 on the frozen suite
bench/.venv/bin/python bench/scripts/run_judge_bench.py --datasets bench/datasets/python_all.jsonl \
  --arm eg-judge-metal --threshold 0.754 --arm-label b1-metal --out bench/results/arm-b1-metal-python.jsonl
bench/.venv/bin/python bench/scripts/run_judge_bench.py --datasets bench/datasets/rust_all.jsonl \
  --arm eg-judge-metal --threshold 0.5545 --arm-label b1-metal --out bench/results/arm-b1-metal-rust.jsonl

# Opt-0 pipeline (Colab T4)
python3 scripts/train_bi_encoder.py --train .tmp/data/py_v2_train/train.jsonl \
  --out-dir .tmp/checkpoints/py-v2-opt0 --epochs 30 --batch-size 32 --lr 1e-4
python3 scripts/quantize.py --model .tmp/checkpoints/py-v2-opt0 --formats int8 --verify
python3 scripts/quantize.py --model .tmp/checkpoints/py-v2-opt0 --formats int8
EG_ENGRAM_MODELS=.tmp/models-v2 bench/.venv/bin/python bench/scripts/run_judge_bench.py \
  --datasets bench/datasets/python_all.jsonl bench/datasets/rust_all.jsonl \
  --arm eg-judge-metal --threshold python=0.7455,rust=0.53 --arm-label opt0-metal \
  --out bench/results/arm-opt0-metal.jsonl

# Statistics
bench/.venv/bin/python bench/scripts/bootstrap_delta.py --base bench/results/arm-metal.jsonl \
  --candidate bench/results/arm-b1-metal.jsonl --language python --slice s1_semantic
```

`bench/.venv` carries the corpus import dependencies (`attrs`, `typing_extensions`, `urllib3`, `idna`, `certifi`, `charset-normalizer`, `flask`, `werkzeug`, `jinja2`, `httpx`, `httpcore`, `black`, `jsonschema`, `multidict`, `yarl`). It is gitignored.
