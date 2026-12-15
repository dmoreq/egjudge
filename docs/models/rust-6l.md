---
language: code
license: apache-2.0
tags: [code, clone-detection, bi-encoder, modernbert, rust, engram]
metrics: [f1, auc]
model-index:
  - name: engram-rust-6l
    results:
      - task: {type: text-classification}
        dataset: {name: engram-rust-s1-semantic-2026-12-14b, type: custom}
        metrics:
          - {type: auc, value: 1.0000}
          - {type: f1, value: 0.9655}
---

# engram/rust-6l: Rust Code Duplicate Bi-Encoder

Offline-first 6-layer ModernBERT bi-encoder for Rust duplicate detection and semantic embedding. Runs locally through [`engram-judge`](https://github.com/dmoreq/engram-judge) with zero network access, zero Python at runtime, and zero background daemons.

Distilled from `engram/rust-10l` (`jhu-clsp/ettin-encoder-32m` MIT init, `6,176` train pairs: `3,500` offline Rust `alpha_rename` + callee-aware hard negatives and `474` LLM rewrites) onto a Block-Influence-selected 6-layer (`6l`) body (`[0, 1, 3, 6, 8, 9]`), then quantised to per-row INT8 (`scripts/quantize.py`).

## Model Details

| Property | Value |
| :--- | :--- |
| Hub Repository | [DMoreQ/engram-judge-rust](https://huggingface.co/DMoreQ/engram-judge-rust) |
| Architecture | ModernBERT bi-encoder, 6 layers (`[full, sliding, full, sliding, sliding, full]`), 384 hidden, 6 heads, mean pooling |
| Precision | Per-row INT8 (`.q8` + `.scale`), lazy on-device `TokEmbeddings::Int8` |
| Disk | `27.2 MB` (`v3`; `v2` was `27.93 MB`) |
| Vocabulary | `50,368` |
| Teacher | `engram/rust-10l` (10L, MIT, `800` steps, `max_len = 1024`) |
| Training | Rank self-distillation, `1,200` steps, `max_len = 1024` |
| Default Serving Window | `max_len = 2048`, calibrated threshold `0.666` (`v3`; `v2` was `0.538`) |

## Shipped Runtime Benchmark (`P1`, Apple M3 Metal, Batch 1)

Protocol `P1 = cosine * syntax_factor` (no typed veto), measured directly with `target/release/eg-judge` at `--max-len 2048` on `s1_balanced` test (`252` pairs, median `766` sub-word tokens, p90 `1,245`) and `s4_rust_control` test (`120` pairs). Peak RSS is `max` of `/usr/bin/time -l`.

| Checkpoint | Precision | Python S1 / S4 | Rust S1-bal AUC (F1) | Rust S4-ctrl AUC | p50 (p95) Metal | Peak RSS | Disk |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rust-10l` (reference) | F16 | `out of scope` | `0.9421` (`0.8716` @ `0.44`) | `0.9956` | `72.6 ms` (`115.3 ms`) | `187.2 MB` | `65.90 MB` |
| `engram/rust-6l` (`KD-6L-BI`) | F16 | `out of scope` | `0.9405` (`0.8841` @ `0.53`) | `0.9983` | `40.5 ms` (`62.3 ms`) | `167.0 MB` | `55.87 MB` |
| **`engram/rust-6l` (shipped)** | **INT8** | `out of scope` | **`0.9414` (`0.8841` @ `0.53`)** | **`0.9985`** | **`41.4 ms` (`59.4 ms`)** | **`124.6 MB`** | **`29.28 MB`** |

### External suite revision `2026-12-14b` (`bench/`, INT8, Apple M3)

Zero-leakage suite on `clap` + `ripgrep` (`89` pairs: `60` `S1`, `16` `S4`, `13` `S5`), `--max-len 2048`, rustc-verified ground truth. Suite identity: [`bench/datasets/SUITE.md`](../../bench/datasets/SUITE.md). Length-only AUC on `S1` is `0.500`. Threshold `0.538` calibrated on `bench/dev/datasets/rust_all.jsonl` (`204` non-`S4` pairs, Dev `balanced_f1 = 0.9755`, `MCC = 0.9510`).

| Arm | Slice | n | F1 | AUC | Precision | Recall | p50 / p95 Metal | p50 / p95 CPU | Peak RSS (Metal / CPU) | Disk |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v3` (`t=0.666`, Metal, shipped)** | `S1_semantic` | 60 | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.90 / 6.63 ms`** | **`0.90 / 6.84 ms`** | `not measured` | `27.2 MB` |
| **`v3` (`t=0.666`, Metal, shipped)** | `S5_boilerplate` | 13 | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.00 / 0.88 ms`** | **`0.00 / 0.88 ms`** | `not measured` | `27.2 MB` |
| **`v3` (`t=0.666`, Hybrid, shipped)** | `S4_near_miss` | 16 | **`1.000`** | `0.100` | **`1.000`** | **`1.000`** | **`2.70 / 7.05 ms`** | — | `not measured` | `27.2 MB` |
| `v2` (`t=0.538`, Metal) | `S1_semantic` | 60 | `0.966` | `1.000` | `1.000` | `0.933` | `1.10 / 12.35 ms` (`5.35 / 11.61 ms` pre-cache) | `22.45 / 50.62 ms` | `118.8 / 129.2 MB` | `27.93 MB` |
| `v2` (`t=0.538`, Metal) | `S5_boilerplate` | 13 | `1.000` | `1.000` | `1.000` | `1.000` | `5.00 / 6.38 ms` | `22.20 / 32.68 ms` | `118.8 / 129.2 MB` | `27.93 MB` |
| `v2` (`t=0.538`, Hybrid) | `S4_near_miss` | 16 | `1.000` | `0.100` | `1.000` | `1.000` | `6.55 / 11.25 ms` | — | `118.8 MB` | `27.93 MB` |
| `v1` (`t=0.53`, Hybrid) | `S1_semantic` | 60 | `0.790` | `0.991` | `0.652` | `1.000` | `5.15 / 11.73 ms` | — | `not measured` | `55.86 MB` |
| `v1` (`t=0.6605`, Hybrid) | `S1_semantic` | 60 | `0.967` | `0.991` | `0.967` | `0.967` | `5.15 / 12.00 ms` | — | `not measured` | `55.86 MB` |

All Rust v2 release gates pass: `S1` F1 `0.9655 >= 0.92`, `S1` AUC `1.000 >= 0.985`, `S5` AUC `1.000`, `S4` Hybrid MCC `1.000 > 0.70`, and PyTorch-to-Rust F32 parity (`max |delta| = 1e-06`, `min_cosine = 1.0`).

Historical v1 (`R2-v3`, `KD-6L-BI`) slice measurements:
- `s1_balanced` test (`252` pairs): AUC `0.9414`, F1 `0.8841` at `0.53`.
- `s2_rust_mutants` (test, `195` pairs): AUC `0.6573`.

## Intended Use & Limits

- **In scope**: Rust anti-reinvention duplicate checks (`similarity`) and local Rust code vector search (`embed`).
- **Out of scope**: Python, JavaScript, TypeScript, Java, C# (use a language-specific sibling checkpoint).
- **Serving window requirement**: Serving **must** use `--max-len 2048` (configured automatically via `"max_len": 2048` in `index.json`). Rust snippets have a `766`-token median and `1,245`-token p90; truncating to `512` drops `77.3%` of pairs to prefixes.
- **Near-miss mutants**: Single-site AST mutants (`s2_rust_mutants` AUC `0.6573`) are near the bi-encoder pooling floor. Use `engram` deterministic token/AST checks to resolve that band.

## Files

| File | Purpose |
| :--- | :--- |
| `model.safetensors` | Per-row INT8 weights (`name.q8` + `name.scale`; norms in F16) |
| `encoder/config.json` | ModernBERT config (`6` layers, explicit `layer_types`, `384` hidden, `50,368` vocab) |
| `tokenizer/tokenizer.json` | Byte-level BPE tokenizer (no baked-in `truncation` block) |
| `lazy.json` | Runtime manifest (`checkpoint`, `weight_prefix`, `pooling: "mean"`) |
| `recipe.json` | Calibrated decision threshold (`0.666` for `v3`) |

## Loading

```sh
hf download DMoreQ/engram-judge-rust --local-dir ~/.engram/judge/models/rust-6l
# ~/.engram/judge/models/index.json:
# {"schema":1,"default":"python","languages":{"rust":{"dir":"rust-6l","checkpoint":"engram/rust-6l-v3","threshold":0.666,"max_len":2048}}}
eg-judge device-info --language rust
```
