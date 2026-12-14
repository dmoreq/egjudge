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

Distilled from `engram/rust-10l` (`R2-v3`, `jhu-clsp/ettin-encoder-32m` MIT init, `data-v3` `18,272` triples) onto a Block-Influence-selected 6-layer body (`[0, 1, 6, 7, 8, 9]`), then quantised to per-row INT8 (`scripts/quantize_owl.py`).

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
