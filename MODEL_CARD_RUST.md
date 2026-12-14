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

# engram/rust-6l: Rust code duplicate bi-encoder

Offline-first ModernBERT bi-encoder for Rust duplicate detection. Runs entirely locally through [`engram-judge`](https://github.com/dmoreq/engram-judge) with zero network access, zero Python at runtime, and zero background daemons.

Distilled from `engram/rust-10l` (`R2-v3`, `jhu-clsp/ettin-encoder-32m` MIT init) onto a Block-Influence-selected 6-layer body (`[0, 1, 6, 7, 8, 9]`), then quantised to per-row INT8 (`scripts/quantize_owl.py`).

## Model details

| Property | Value |
| --- | --- |
| Architecture | ModernBERT bi-encoder, 6 layers (`[full, sliding, full, sliding, sliding, full]`), 384 hidden, 6 heads, mean pooling |
| Precision | INT8 (per-row `.q8`, lazy on-device embedding dequantisation) |
| Disk | 29.3 MB |
| Vocabulary | 50,368 |
| Teacher | `engram/rust-10l` (10L, MIT, `data-v3` 18,272 triples) |
| Training | Rank self-distillation, 1,200 steps, `max_len` 1024 |

## Measured quality (`s1_balanced` test 252 pairs, threshold `0.53`, `P1`, `--max-len 2048`)

| Slice | AUC | F1 | Threshold |
| --- | ---: | ---: | ---: |
| `s1_balanced` (test, 252 pairs) | **0.9414** | **0.8841** | 0.53 |
| `s2_rust_mutants` (test, 195 pairs) | 0.6573 | — | — |
| `s4_rust_control` (test, 120 pairs) | 0.9985 | — | — |

## Performance (`target/release/eg-judge`, Apple M3 Metal, batch 1, `--max-len 2048`)

| Property | Value |
| --- | --- |
| p50 | 41.4 ms per pair |
| p95 | 59.4 ms |
| Peak RSS | 124.6 MB |
| Disk | 29.3 MB |

**Serving uses `--max-len 2048`** (configured automatically via `"max_len": 2048` in `index.json`).

## Loading

```sh
hf download DMoreQ/engram-judge-rust --local-dir ~/.engram/judge/models/rust-6l
eg-judge device-info --language rust
```
