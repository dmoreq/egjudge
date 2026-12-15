# `eg-judge` v3 INT8 Benchmark Report

- **Date**: `2026-12-16`
- **Checkpoints**: `engram/python-6l-v3` (`t=0.5702`, `max_len=512`), `engram/rust-6l-v3` (`t=0.666`, `max_len=2048`), `engram/typescript-6l-v3` (`t=0.65`, `max_len=1024`) — all 6-layer (`[0, 1, 3, 6, 8, 9]`), `26.9M` params, per-row INT8 (`27.2 MB` each).
- **Hardware**: Apple M3 (Metal + CPU).
- **Suites**:
  - Frozen Track A (`bench/datasets/`, rev `2026-12-14b`, `408` pairs: `319` Python [`200` `S1`, `80` `S4`, `39` `S5`], `89` Rust [`60` `S1`, `16` `S4`, `13` `S5`]).
  - Dev calibration (`bench/dev/datasets/`, `522` pairs: `258` Python, `264` Rust).
  - TypeScript holdout (`200` pairs from `train_typescript.jsonl`).

## 1. Track A Head-to-Head (`bench/` rev `2026-12-14b`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/bench-pareto-dark.svg" />
    <img src="../../assets/bench-pareto-light.svg" width="100%" alt="Pareto Frontier: S1 Semantic F1 vs p50 Latency" />
  </picture>
</p>

### 1.1 Protocol `P1` (`cosine * syntax_factor`, no veto)

| Arm (`P1`) | Python S1 F1 (AUC) | Python S4 F1 / AUC | Rust S1 F1 (AUC) | Rust S4 F1 / AUC | p50 (p95) Py | p50 (p95) Rs | Peak RSS | Disk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eg-judge` **v3** (INT8, Metal) | `0.995` (`1.000`) | `0.667` / `0.465` | **`1.000`** (`1.000`) | `0.545` / `0.100` | **`2.4 ms`** (`13.4 ms`) | **`0.9 ms`** (`6.6 ms`) | `not measured` | `27.2 MB` |
| `eg-judge` **v3** (INT8, CPU) | `0.995` (`1.000`) | `0.667` / `0.465` | **`1.000`** (`1.000`) | `0.545` / `0.100` | `2.15 ms` (`12.3 ms`) | `0.9 ms` (`6.8 ms`) | `not measured` | `27.2 MB` |
| `eg-judge` `v2` (INT8, Metal) | `1.000` (`1.000`) | `0.667` / `0.535` | `0.966` (`1.000`) | `0.545` / `0.100` | `3.25 ms` (`27.2 ms`) | `1.1 ms` (`12.3 ms`) | `124.8` / `118.8 MB` | `27.9 MB` |

Note: `S5` boilerplate F1 is `1.000` (`AUC = 1.000`) for both `v3` and `v2` across Python (`n=39`) and Rust (`n=13`).

### 1.2 Protocol `Hybrid` (`P1 + deterministic single-site operator/literal veto`)

| Arm (`Hybrid`) | Python S1 F1 (AUC) | Python S4 F1 / AUC | Rust S1 F1 (AUC) | Rust S4 F1 / AUC | p50 (p95) Py S1 / S4 | p50 (p95) Rs S1 / S4 | Peak RSS | Disk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` **v3** (INT8, Metal) | `0.995` (`1.000`) | **`1.000`** / `0.465` | **`1.000`** (`1.000`) | **`1.000`** / `0.100` | `2.4` / `4.8 ms` (`12.8` / `18.8 ms`) | `0.9` / `2.7 ms` (`8.2` / `7.1 ms`) | `not measured` | `27.2 MB` |
| `Hybrid` `v2` (INT8, Metal) | `1.000` (`1.000`) | `1.000` / `0.535` | `0.966` (`1.000`) | `1.000` / `0.100` | `4.1` / `7.7 ms` (`20.8` / `32.3 ms`) | `0.95` / `5.55 ms` (`11.3` / `17.1 ms`) | `124.8` / `118.8 MB` | `27.9 MB` |

### 1.3 Protocol `LLM-Direct` (Prompt-Only JSON Reference Baselines)

Measured on `bench/` rev `2026-12-14b` (`ibm/granite-4.0-h-small`) and the earlier `v1.1.5` Track A suite (`n=100` Py S1, `n=20` Rs S4; full details in [`2026-12-14_kaggle-llm-head-to-head-benchmark.md`](2026-12-14_kaggle-llm-head-to-head-benchmark.md)).

| Arm (`LLM-Direct`) | Suite | Python S1 F1 (AUC) | Python S4 F1 | Rust S1 F1 (AUC) | Rust S4 F1 | p50 Py | p50 Rs | $/1k pairs | Disk |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ibm/granite-4.0-h-small` | `2026-12-14b` | `0.874` (`0.516`) | `0.727` | `0.921` (`0.617`) | `0.632` | `2,990 ms` | `2,429 ms` | `~0.00` | `API` |
| `anthropic/claude-sonnet-5` | `v1.1.5` | `1.000` (`1.000`) | `1.000` | `0.983` (`1.000`) | `1.000` | `906 ms` | `899 ms` | `0.45` | `API` |
| `google/gemini-3-flash-preview` | `v1.1.5` | `1.000` (`1.000`) | `1.000` | `0.983` (`1.000`) | `1.000` | `855 ms` | `828 ms` | `0.13` | `API` |
| `openai/gpt-5.4-nano` | `v1.1.5` | `0.990` (`0.954`) | `0.963` | `0.983` (`0.956`) | `0.923` | `1,063 ms` | `946 ms` | `0.06` | `API` |

## 2. TypeScript `v3` & Dev Calibration

- **TypeScript `v3` (`n=200` holdout)**: **`F1 = 0.995`**, `Precision = 1.000`, `Recall = 0.991` (`TP=108, FP=0, TN=91, FN=1`), **`p50 = 8.7 ms`**, `Disk = 27.2 MB`, `Peak RSS = not measured`.
- **Dev Calibration (`bench/dev/datasets/`, excluding `s4_near_miss`)**:
  - Python (`n=178`): `threshold = 0.5702`, `f1_duplicate = 0.9721`, `MCC = 0.9439`.
  - Rust (`n=204`): `threshold = 0.6660`, `f1_duplicate = 0.9754`, `MCC = 0.9510`.

## 3. Observations

1. **Rust `S1` reached `1.000` F1** (`+3.4 pp` over `v2` `0.966`) at `0.9 ms` p50 on Metal with `embed_cache` + batched forward pass.
2. **Standalone `P1` on `S4` near-miss** remains a pooling floor (`0.667` Py, `0.545` Rs); pairing with `engram`'s deterministic single-site veto (`Hybrid`) achieves **`1.000` F1** on both languages at `< 5 ms`.
