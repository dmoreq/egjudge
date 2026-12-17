---
language: code
license: apache-2.0
tags: [code, clone-detection, bi-encoder, modernbert, typescript, engram]
metrics: [f1]
model-index:
  - name: engram-typescript-6l-v3
    results:
      - task: {type: text-classification}
        dataset: {name: engram-typescript-holdout-200, type: custom}
        metrics:
          - {type: f1, value: 0.995}
---

# engram/typescript-6l-v3: TypeScript Code Duplicate Bi-Encoder

Offline-first 6-layer ModernBERT bi-encoder for TypeScript and JavaScript duplicate detection and semantic embedding. Runs locally through [`engram-judge`](https://github.com/dmoreq/engram-judge) with zero network access, zero Python at runtime, and zero background daemons.

## Model Details

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/model-compression-dark.svg" />
    <img src="../../assets/model-compression-light.svg" width="100%" alt="Checkpoint compression and speedup from v1 to v3" />
  </picture>
</p>

| Property | Value |
| :--- | :--- |
| Hub Repository | [DMoreQ/engram-judge-typescript](https://huggingface.co/DMoreQ/engram-judge-typescript) |
| Architecture | ModernBERT bi-encoder, 6 layers (`6l`, BI-selected `[0, 1, 3, 6, 8, 9]`, `26.9M` params), 384 hidden, 6 heads, mean pooling |
| Precision | Per-row INT8 (`.q8` + `.scale`), lazy on-device `TokEmbeddings::Int8` |
| Disk | `27.2 MB` |
| Vocabulary | `50,368` (byte-level BPE) |
| Default Serving Window | `max_len = 1024`, calibrated threshold `0.65` |

## Holdout Benchmark (`P1`, Apple M3 Metal)

Measured on a `200`-pair TypeScript holdout (`train_typescript.jsonl`) using `P1 = cosine * syntax_factor` at `max_len = 1024`, `t = 0.65`.

| Checkpoint | Precision | Holdout F1 | Precision | Recall | p50 Metal | Peak RSS | Disk |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`engram/typescript-6l-v3`** | **INT8** | **`0.995`** (`TP=108, FP=0, TN=91, FN=1`) | **`1.000`** | **`0.991`** | **`8.7 ms`** | `not measured` | **`27.2 MB`** |

## Intended Use & Limits

- **In scope**: TypeScript/JavaScript anti-reinvention duplicate checks (`similarity`) and local code vector search (`embed`).
- **Out of scope**: Python and Rust (use `engram/python-6l-v3` and `engram/rust-6l-v3`).

## Files

| File | Purpose |
| :--- | :--- |
| `model.safetensors` | Per-row INT8 weights (`name.q8` + `name.scale`; norms in F16) |
| `encoder/config.json` | ModernBERT config (`6` layers, `384` hidden, `50,368` vocab) |
| `tokenizer/tokenizer.json` | Byte-level BPE tokenizer |
| `lazy.json` | Runtime manifest (`checkpoint`, `weight_prefix`, `pooling: "mean"`) |
| `recipe.json` | Calibrated decision threshold (`0.65`) |

## Loading

```sh
# ~/.engram/judge/models/index.json:
# {"schema":1,"default":"python","languages":{"typescript":{"dir":"typescript-6l","checkpoint":"engram/typescript-6l-v3","threshold":0.65,"max_len":1024}}}
eg-judge device-info --language typescript
```
