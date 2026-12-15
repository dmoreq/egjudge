# `eg-judge` v3 INT8 Benchmark Report

- **Date**: `2026-12-16`
- **Checkpoints**: `engram/python-6l-v3` (`t=0.5702`, `max_len=512`), `engram/rust-6l-v3` (`t=0.666`, `max_len=2048`), `engram/typescript-6l-v3` (`t=0.65`, `max_len=1024`) — all 6-layer (`[0, 1, 3, 6, 8, 9]`), `26.9M` params, per-row INT8 (`27.2 MB` each).
- **Hardware**: Apple M3 (Metal + CPU).
- **Suites**:
  - Frozen Track A (`bench/datasets/`, `408` pairs: `319` Python, `89` Rust).
  - Dev calibration (`bench/dev/datasets/`, `522` pairs: `258` Python, `264` Rust).
  - TypeScript holdout (`200` pairs from `train_typescript.jsonl`).

## 1. Track A Head-to-Head (`v3` vs `v2` vs Kaggle LLMs)

`P1 = cosine * syntax_factor`; `Hybrid = P1 + deterministic single-site operator/literal veto`; `LLM-Direct = prompt-only JSON`.

| Arm | Lang | `S1` F1 (`AUC`) | `S4` F1 | `S5` F1 | p50 Metal | $/1k pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `eg-judge` **v3** (INT8, Metal, `P1`) | Python | `0.995` (`1.000`) | `0.667` | **`1.000`** | **`2.4 ms`** | `0.00` |
| `Hybrid` **v3** (Metal + veto) | Python | `0.995` (`1.000`) | **`1.000`** | **`1.000`** | `2.4–4.8 ms` | `0.00` |
| `eg-judge` **v3** (INT8, Metal, `P1`) | Rust | **`1.000`** (`1.000`) | `0.545` | **`1.000`** | **`0.9 ms`** | `0.00` |
| `Hybrid` **v3** (Metal + veto) | Rust | **`1.000`** (`1.000`) | **`1.000`** | **`1.000`** | `0.9–2.7 ms` | `0.00` |
| `eg-judge` `v2` (INT8, Metal, `P1`) | Py / Rs | `1.000` / `0.966` | `0.667` / `0.545` | `1.000` / `1.000` | `3.2 ms` / `1.1 ms` | `0.00` |
| `ibm/granite-4.0-h-small` (`LLM-Direct`) | Py / Rs | `0.874` / `0.921` | `0.727` / `0.632` | `0.884` / `1.000` | `2,990 ms` / `2,429 ms` | `~0.00` |
| `anthropic/claude-sonnet-5` (`v1.1.5` suite) | Py / Rs | `1.000` / `0.983` | `1.000` / `1.000` | `1.000` / `1.000` | `906 ms` / `899 ms` | `0.45` |
| `google/gemini-3-flash-preview` (`v1.1.5` suite) | Py / Rs | `1.000` / `0.983` | `1.000` / `1.000` | `1.000` / `1.000` | `855 ms` / `828 ms` | `0.13` |
| `openai/gpt-5.4-nano` (`v1.1.5` suite) | Py / Rs | `0.990` / `0.983` | `0.963` / `0.923` | `1.000` / `1.000` | `1,063 ms` / `946 ms` | `0.06` |

## 2. TypeScript `v3` & Dev Calibration

- **TypeScript `v3` (`n=200` holdout)**: **`F1 = 0.995`**, `Precision = 1.000`, `Recall = 0.991` (`TP=108, FP=0, TN=91, FN=1`), **`p50 = 8.7 ms`**.
- **Dev Calibration (`bench/dev/datasets/`, excluding `s4_near_miss`)**:
  - Python (`n=178`): `threshold = 0.5702`, `f1_duplicate = 0.9721`, `MCC = 0.9439`.
  - Rust (`n=204`): `threshold = 0.6660`, `f1_duplicate = 0.9754`, `MCC = 0.9510`.

## 3. Observations

1. **Rust `S1` reached `1.000` F1** (`+3.4 pp` over `v2` `0.966`) at `0.9 ms` p50 on Metal with `embed_cache` + batched forward pass.
2. **Standalone `P1` on `S4` near-miss** remains a pooling floor (`0.667` Py, `0.545` Rs); pairing with `engram`'s deterministic single-site veto (`Hybrid`) achieves **`1.000` F1** on both languages at `< 5 ms`.
