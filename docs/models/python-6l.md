---
language: code
license: apache-2.0
tags: [code, clone-detection, bi-encoder, modernbert, python, engram]
metrics: [f1, auc]
model-index:
  - name: engram-python-6l
    results:
      - task: {type: text-classification}
        dataset: {name: engram-python-s1, type: custom}
        metrics:
          - {type: f1, value: 0.9417}
          - {type: auc, value: 0.9893}
---

# engram/python-6l: Python Code Duplicate Bi-Encoder

Offline-first 6-layer ModernBERT bi-encoder for Python duplicate detection and semantic embedding. Runs locally through [`engram-judge`](https://github.com/dmoreq/engram-judge) with zero network access, zero Python at runtime, and zero background daemons.

Trained on Python pairs only (`engram` language-registry architecture). For Rust or other languages, serve a sibling checkpoint such as `engram/rust-6l`.

## Model Details

| Property | Value |
| :--- | :--- |
| Hub Repository | [DMoreQ/engram-judge-python](https://huggingface.co/DMoreQ/engram-judge-python) |
| Architecture | ModernBERT bi-encoder, 6 layers, 384 hidden, 6 heads, mean pooling |
| Precision | Per-row INT8 (`.q8` + `.scale`), lazy on-device `TokEmbeddings::Int8` |
| Disk | `30.74 MB` (directory sum) |
| Vocabulary | `50,368` (byte-level BPE, shared with `2g` base) |
| Default Serving Window | `max_len = 512`, calibrated threshold `0.52` |

## Shipped Runtime Benchmark (`P1`, Apple M3 Metal, Batch 1)

Protocol `P1 = cosine * syntax_factor` (no typed veto), measured directly with `target/release/eg-judge` on `s1_multilang` Python (`n=200`, `--max-len 512`, threshold `0.52`). Peak RSS is `max` of `/usr/bin/time -l`.

| Checkpoint | Precision | Python S1 F1 (AUC) | Python S4 AUC | Rust S1 / S4 | p50 (p95) Metal | Peak RSS | Disk |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| `engram/python-6l` | F16 | `0.9423` (`0.9892`) | `not measured` | `out of scope` | `12.4 ms` (`30.5 ms`) | `170.3 MB` | `57.32 MB` |
| **`engram/python-6l` (shipped)** | **INT8** | **`0.9417` (`0.9893`)** | `not measured` | `out of scope` | **`9.6 ms` (`22.8 ms`)** | **`125.8 MB`** | **`30.74 MB`** |

## Historical Development Benchmark (`P2`, F16, Typed Veto)

Measured during model selection on frozen slices (threshold fitted on dev split per language, typed veto applied). `P2` is not mixed with `P1` above.

| Model | Python S1 F1 (AUC) | Python S4 AUC | Rust S4 AUC (regression check) | p50 Metal | Peak RSS | Disk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2g` (10L Java+Python base) | `0.9208` (`0.9824`) | — | `0.5871` | `31.7 ms` | `180.3 MB` | `64.2 MB` |
| `1,200`-step Java+Python control | `0.9275` (`0.9774`) | — | — | — | — | `63.8 MB` |
| **`engram/python-6l` (F16, P2)** | **`0.9600` (`0.9872`)** | `0.3738` | `0.5213` | `21.4 ms` | `161.0 MB` | `53.74 MB` (weights) |

Pooled 5-fold cross-fit over dev+test (`200` positives) puts `engram/python-6l` at **`+3.22` F1 over `2g` (`95% CI [+0.70, +5.98]`)**.

## Intended Use & Limits

- **In scope**: Python anti-reinvention duplicate checks (`similarity`) and local Python code vector search (`embed`).
- **Out of scope**: Rust, JavaScript, TypeScript, Java, C# (use a language-specific sibling checkpoint).
- **Near-miss sensitivity**: Pooled bi-encoder embeddings do not reliably separate single-token operator/literal edits (`Python S4 AUC 0.3738`). Pair with `engram` deterministic token/AST checks for that band.
- **Tokenizer truncation note**: Early `python-6l` tokenizer exports carried a `256`-token truncation entry; ensure `tokenizer/tokenizer.json` has no `truncation` cap when serving at `max_len = 512`.

## Files

| File | Purpose |
| :--- | :--- |
| `model.safetensors` | Per-row INT8 weights (`name.q8` + `name.scale`; norms in F16) |
| `encoder/config.json` | ModernBERT config (`6` layers, `384` hidden, `50,368` vocab) |
| `tokenizer/tokenizer.json` | Byte-level BPE tokenizer |
| `lazy.json` | Runtime manifest (`checkpoint`, `weight_prefix`, `pooling: "mean"`) |
| `recipe.json` | Calibrated decision threshold (`0.52`) |

## Loading

```sh
hf download DMoreQ/engram-judge-python --local-dir ~/.engram/judge/models/python-6l
# ~/.engram/judge/models/index.json:
# {"schema":1,"default":"python","languages":{"python":{"dir":"python-6l","checkpoint":"engram/python-6l","threshold":0.52,"max_len":512}}}
eg-judge device-info --language python
```
