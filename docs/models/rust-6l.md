---
language: code
license: apache-2.0
tags: [code, clone-detection, bi-encoder, modernbert, rust, engram]
metrics: [f1, auc]
model-index:
  - name: engram-rust-6l
    results:
      - task: {type: text-classification}
        dataset: {name: engram-rust-s1-balanced, type: custom}
        metrics:
          - {type: auc, value: 0.9414}
          - {type: f1, value: 0.8841}
---

# engram/rust-6l: Rust Code Duplicate Bi-Encoder

Offline-first 6-layer ModernBERT bi-encoder for Rust duplicate detection and semantic embedding. Runs locally through [`engram-judge`](https://github.com/dmoreq/engram-judge) with zero network access, zero Python at runtime, and zero background daemons.

Distilled from `engram/rust-10l` (`R2-v3`, `jhu-clsp/ettin-encoder-32m` MIT init, `data-v3` `18,272` triples) onto a Block-Influence-selected 6-layer body (`[0, 1, 6, 7, 8, 9]`), then quantised to per-row INT8 (`scripts/quantize.py`).

## Model Details

| Property | Value |
| :--- | :--- |
| Hub Repository | [DMoreQ/engram-judge-rust](https://huggingface.co/DMoreQ/engram-judge-rust) |
| Architecture | ModernBERT bi-encoder, 6 layers (`[full, sliding, full, sliding, sliding, full]`), 384 hidden, 6 heads, mean pooling |
| Precision | Per-row INT8 (`.q8` + `.scale`), lazy on-device `TokEmbeddings::Int8` |
| Disk | `29.28 MB` (directory sum) |
| Vocabulary | `50,368` |
| Teacher | `engram/rust-10l` (10L, MIT, `data-v3` `18,272` triples) |
| Training | Rank self-distillation, `1,200` steps, `max_len = 1024` |
| Default Serving Window | `max_len = 2048`, calibrated threshold `0.53` |

## Shipped Runtime Benchmark (`P1`, Apple M3 Metal, Batch 1)

Protocol `P1 = cosine * syntax_factor` (no typed veto), measured directly with `target/release/eg-judge` at `--max-len 2048` on `s1_balanced` test (`252` pairs, median `766` sub-word tokens, p90 `1,245`) and `s4_rust_control` test (`120` pairs). Peak RSS is `max` of `/usr/bin/time -l`.

| Checkpoint | Precision | Python S1 / S4 | Rust S1-bal AUC (F1) | Rust S4-ctrl AUC | p50 (p95) Metal | Peak RSS | Disk |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rust-10l` (reference) | F16 | `out of scope` | `0.9421` (`0.8716` @ `0.44`) | `0.9956` | `72.6 ms` (`115.3 ms`) | `187.2 MB` | `65.90 MB` |
| `engram/rust-6l` (`KD-6L-BI`) | F16 | `out of scope` | `0.9405` (`0.8841` @ `0.53`) | `0.9983` | `40.5 ms` (`62.3 ms`) | `167.0 MB` | `55.87 MB` |
| **`engram/rust-6l` (shipped)** | **INT8** | `out of scope` | **`0.9414` (`0.8841` @ `0.53`)** | **`0.9985`** | **`41.4 ms` (`59.4 ms`)** | **`124.6 MB`** | **`29.28 MB`** |

### External suite revision `2026-12-14b` (`bench/`, INT8, `P1`, Apple M3)

Zero-leakage suite on `clap` + `ripgrep` (`89` pairs: `60` `S1`, `16` `S4`, `13` `S5`), `--max-len 2048`, rustc-verified ground truth. Suite identity: [`bench/datasets/SUITE.md`](../../bench/datasets/SUITE.md). Length-only AUC on `S1` is `0.500`.

| Arm | Slice | n | F1 | AUC | Precision | Recall | p50 / p95 Metal | p50 / p95 CPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped `t=0.53` | `S1_semantic` | 60 | `0.789` | `0.991` | `0.652` | `1.000` | `4.7 / 10.8 ms` | `20.1 / 40.3 ms` |
| shipped `t=0.53` | `S4_near_miss` | 16 | `0.545` | `0.217` | `0.375` | `1.000` | `6.0 / 10.7 ms` | `26.5 / 48.4 ms` |
| shipped `t=0.53` | `S5_boilerplate` | 13 | `0.625` | `1.000` | `0.455` | `1.000` | `4.8 / 6.5 ms` | `19.0 / 26.7 ms` |
| calibrated `t=0.5545` (dev) | `S1_semantic` | 60 | `0.800` | `0.991` | `0.667` | `1.000` | `4.8 / 10.8 ms` | — |
| calibrated `t=0.5545` (dev) | `S4_near_miss` | 16 | `1.000` | `0.217` | `1.000` | `1.000` | `6.2 / 10.7 ms` | — |

`S4` AUC stays below `0.5` because label `1` is a verified rename clone and label `0` a single-site operator mutant: the checkpoint scores a lexically unchanged mutant *higher* than a renamed clone. Calibration moves `S1` F1 to `0.800` (`+1.05 pp`, `p = 1.0`, not significant) and the deterministic AST veto is what carries `S4` to `MCC 1.000`. The Rust `S1` gate (`F1 >= 0.92`) is **not met**; the dev calibration slice (`20` non-`S4` pairs, perfect separation at `0.5545`) is too small to place a threshold that generalises to the hardened negatives in this suite. Details: [`docs/reports/2026-12-14_python-v2-ablation-comparison.md`](../reports/2026-12-14_python-v2-ablation-comparison.md).

Additional frozen-slice measurements (`engram/rust-6l`, `--max-len 2048`):

- `s2_rust_mutants` (test, `195` pairs): AUC `0.6573`.
- PyTorch F32 vs Rust F16 runtime parity (`KD-6L-BI`): `max |delta| = 9.33e-4`, `|delta AUC| = 0.0000`.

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
| `recipe.json` | Calibrated decision threshold (`0.53`) |

## Loading

```sh
hf download DMoreQ/engram-judge-rust --local-dir ~/.engram/judge/models/rust-6l
# ~/.engram/judge/models/index.json:
# {"schema":1,"default":"python","languages":{"rust":{"dir":"rust-6l","checkpoint":"engram/rust-6l","threshold":0.53,"max_len":2048}}}
eg-judge device-info --language rust
```
