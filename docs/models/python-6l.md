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
| `engram/python-6l` | F16 | `0.9423` (`0.9892`) | `0.578` (`v1.1.5` suite, `n=80`) | `out of scope` | `12.4 ms` (`30.5 ms`) | `170.3 MB` | `57.32 MB` |
| **`engram/python-6l` (shipped)** | **INT8** | **`0.9417` (`0.9893`)** | **`0.578` (`v1.1.5` suite, `n=80`)** | `out of scope` | **`9.6 ms` (`22.8 ms`)** | **`125.8 MB`** | **`30.74 MB`** |

### External suite revision `2026-12-14b` (`bench/`, INT8, `P1`, Apple M3)

Zero-leakage suite on `cattrs` + `requests` (`311` pairs: `192` `S1`, `80` `S4`, `39` `S5`), `--max-len 512`. Ground truth is executable: every positive passes a differential probe set and every `S4` mutant diverges on it. Suite identity and counts: [`bench/datasets/SUITE.md`](../../bench/datasets/SUITE.md). Length-only AUC on `S1` is `0.496` / `0.504`, inside the `[0.46, 0.54]` gate.

| Arm | Slice | n | F1 | AUC | Precision | Recall | p50 / p95 Metal | p50 / p95 CPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped `t=0.52` | `S1_semantic` | 192 | `0.621` | `0.719` | `0.488` | `0.854` | `6.0 / 19.8 ms` | `23.5 / 59.6 ms` |
| shipped `t=0.52` | `S4_near_miss` | 80 | `0.709` | `0.599` | `0.557` | `0.975` | `8.6 / 21.0 ms` | `33.0 / 64.3 ms` |
| shipped `t=0.52` | `S5_boilerplate` | 39 | `0.667` | `0.891` | `0.514` | `0.947` | `4.3 / 5.9 ms` | `16.0 / 23.9 ms` |
| calibrated `t=0.754` (dev) | `S1_semantic` | 192 | `0.702` | `0.719` | `0.661` | `0.750` | `6.0 / 19.3 ms` | — |
| calibrated `t=0.754` (dev) | `S5_boilerplate` | 39 | `0.783` | `0.891` | `0.667` | `0.947` | `4.3 / 5.9 ms` | — |
| `python-6l` v2 (`Opt-0`, `t=0.7455`) | `S1_semantic` | 192 | `0.544` | `0.644` | `0.784` | `0.417` | `6.0 / 19.0 ms` | not measured |
| `python-6l` v2 (`Opt-0`, `t=0.7455`) | `S4_near_miss` | 80 | `0.809` | `0.885` | `0.773` | `0.850` | `8.6 / 20.8 ms` | not measured |
| `python-6l` v2 (`Opt-0`, `t=0.7455`) | `S5_boilerplate` | 39 | `0.889` | `0.949` | `0.941` | `0.842` | `4.3 / 5.9 ms` | not measured |
| shipped `t=0.52` + AST veto | `S4_near_miss` | 80 | `0.987` | `0.599` | `1.000` | `0.975` | `8.8 / 23.2 ms` | — |
| v2 (`Opt-0`) + AST veto | `S4_near_miss` | 80 | `0.919` | `0.885` | `1.000` | `0.850` | `8.6 / 20.7 ms` | — |

Threshold recalibration lifts `S1` F1 `+8.12 pp` (`95% CI [+2.95, +13.35]`, McNemar `p < 1e-04`) with AUC unchanged: the shipped checkpoint is a boundary problem on this slice, not a ranking problem. The `v2` checkpoint from the offline-only `Opt-0` retrain trades `S1` (`AUC 0.719 -> 0.644`, `F1 0.621 -> 0.544`) for large near-miss and boilerplate gains (`S4` AUC `0.599 -> 0.885`, `S5` F1 `0.667 -> 0.889`); it does **not** clear the ship gate and is not the released checkpoint.

Full protocol, paired CIs, McNemar, the calibration set, and the retraining pipeline: [`docs/reports/2026-12-14_python-v2-ablation-comparison.md`](../reports/2026-12-14_python-v2-ablation-comparison.md).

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
- **Near-miss sensitivity**: Pooled bi-encoder embeddings do not reliably separate single-token operator/literal edits (`S4` AUC `0.374` historical, `0.599` on suite `2026-12-14b` for v1 and `0.885` for the unreleased v2 checkpoint). At threshold `0.52` the shipped judge labels `97.5%` of `S4` mutants `duplicate` (precision `0.557`), so `P1` alone is a recall instrument there. The single-site AST veto is what makes that band usable: `S4` F1 `0.709 -> 0.987`, MCC `0.302 -> 0.951`.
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
