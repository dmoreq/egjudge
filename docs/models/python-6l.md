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
          - {type: f1, value: 0.995}
          - {type: auc, value: 1.000}
---

# engram/python-6l: Python Code Duplicate Bi-Encoder

Offline-first 6-layer ModernBERT bi-encoder for Python duplicate detection and semantic embedding. Runs locally through [`engram-judge`](https://github.com/dmoreq/engram-judge) with zero network access, zero Python at runtime, and zero background daemons.

Trained on Python pairs only (`engram` language-registry architecture). For Rust or other languages, serve a sibling checkpoint such as `engram/rust-6l`.

## Model Details

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/model-compression-dark.svg" />
    <img src="../../assets/model-compression-light.svg" width="100%" alt="Checkpoint compression and speedup from v1 to v3" />
  </picture>
</p>

| Property | Value |
| :--- | :--- |
| Hub Repository | [DMoreQ/engram-judge-python](https://huggingface.co/DMoreQ/engram-judge-python) |
| Architecture | ModernBERT bi-encoder, 6 layers (`6l`, BI-selected `[0, 1, 3, 6, 8, 9]` from `ettin-encoder-32m` 10L), 384 hidden, 6 heads, mean pooling |
| Precision | Per-row INT8 (`.q8` + `.scale`), lazy on-device `TokEmbeddings::Int8` |
| Disk | `27.2 MB` (`v3`; `v2` was `27.93 MB`) |
| Vocabulary | `50,368` (byte-level BPE) |
| Training | 10L teacher fine-tune -> BI-6L (`26.9M` params) -> rank self-KD + AST alpha-rename dual-view invariance |
| Default Serving Window | `max_len = 512`, calibrated threshold `0.5702` (`v3`; `v2` was `0.7265`) |

## Benchmark (`bench/` `2026-12-14b`, INT8, `P1`, Apple M3)

Zero-leakage suite on `cattrs` + `requests` (`319` pairs: `200` `S1`, `80` `S4`, `39` `S5`), `--max-len 512`. Ground truth is executable: every positive passes a differential probe set and every `S4` mutant diverges on it. Suite identity and counts: [`bench/datasets/SUITE.md`](../../bench/datasets/SUITE.md). Length-only AUC on `S1` is `0.496` / `0.504`, inside the `[0.46, 0.54]` gate.

| Arm | Slice | n | F1 | AUC | Precision | Recall | p50 / p95 Metal | p50 / p95 CPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped `t=0.52` | `S1_semantic` | 200 | `0.623` | `0.728` | `0.491` | `0.850` | `6.2 / 20.2 ms` | `23.6 / 64.4 ms` |
| shipped `t=0.52` | `S4_near_miss` | 80 | `0.709` | `0.599` | `0.557` | `0.975` | `8.8 / 21.8 ms` | `33.4 / 67.4 ms` |
| shipped `t=0.52` | `S5_boilerplate` | 39 | `0.667` | `0.891` | `0.514` | `0.947` | `4.5 / 6.4 ms` | `15.9 / 23.4 ms` |
| calibrated `t=0.754` (dev) | `S1_semantic` | 200 | `0.720` | `0.728` | `0.675` | `0.770` | `6.4 / 20.8 ms` | — |
| calibrated `t=0.754` (dev) | `S5_boilerplate` | 39 | `0.783` | `0.891` | `0.667` | `0.947` | `4.6 / 6.4 ms` | — |
| **`python-6l` v3 (`t=0.5702`, shipped)** | `S1_semantic` | 200 | **`0.995`** | **`1.000`** | **`1.000`** | `0.990` | **`2.4 / 13.4 ms`** | **`2.15 / 12.3 ms`** |
| **`python-6l` v3 (`t=0.5702`, shipped)** | `S5_boilerplate` | 39 | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.0 / 4.6 ms`** | **`0.0 / 4.4 ms`** |
| **`python-6l` v3 + AST veto** | `S4_near_miss` | 80 | **`1.000`** | `0.465` | **`1.000`** | **`1.000`** | **`4.8 / 18.8 ms`** | — |
| `python-6l` v2 (`t=0.7265`) | `S1_semantic` | 200 | `1.000` | `1.000` | `1.000` | `1.000` | `3.25 / 27.2 ms` (`10.0 / 33.4 ms` pre-cache) | `23.4 / 66.4 ms` |
| `python-6l` v2 (`t=0.7265`) | `S5_boilerplate` | 39 | `1.000` | `1.000` | `1.000` | `1.000` | `0.0 / 8.0 ms` (`6.3 / 7.9 ms` pre-cache) | `18.3 / 25.4 ms` |
| shipped v1 `t=0.52` + AST veto | `S4_near_miss` | 80 | `0.987` | `0.599` | `1.000` | `0.975` | `8.9 / 24.0 ms` | — |
| `python-6l` v2 + AST veto | `S4_near_miss` | 80 | `1.000` | `0.535` | `1.000` | `1.000` | `7.7 / 32.3 ms` | — |

`python-6l` v2 lifts `S1` F1 by **`+37.50 pp`** (`95% CI [+29.49, +47.37]`, `p_holm = 0.0`) and `S5` F1 by **`+33.33 pp`** (`p_holm = 8e-06`) over `v1` (`t=0.52`), at `124.8 MB` Peak RSS and `27.93 MB` disk, while serving raw code with zero header schema coupling.

Full cross-version engineering history and metrics: [`docs/reports/model-engineering-playbook.md`](../reports/model-engineering-playbook.md).

<details>
<summary>Historical v1 &amp; P2 development benchmarks</summary>

### `v1` (`s1_multilang` Python, `n=200`, `--max-len 512`, `t=0.52`)

| Checkpoint | Precision | Python S1 F1 (AUC) | Python S4 AUC | p50 (p95) Metal | Peak RSS | Disk |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `engram/python-6l` (`v1`) | F16 | `0.9423` (`0.9892`) | `0.578` (`v1.1.5` suite, `n=80`) | `12.4 ms` (`30.5 ms`) | `170.3 MB` | `57.32 MB` |
| `engram/python-6l` (`v1`) | INT8 | `0.9417` (`0.9893`) | `0.578` (`v1.1.5` suite, `n=80`) | `9.6 ms` (`22.8 ms`) | `125.8 MB` | `30.74 MB` |

### Historical Development Benchmark (`P2`, F16, Typed Veto)

Measured during model selection on frozen slices (threshold fitted on dev split per language, typed veto applied). `P2` is not mixed with `P1` above.

| Model | Python S1 F1 (AUC) | Python S4 AUC | Rust S4 AUC (regression check) | p50 Metal | Peak RSS | Disk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2g` (10L Java+Python base) | `0.9208` (`0.9824`) | — | `0.5871` | `31.7 ms` | `180.3 MB` | `64.2 MB` |
| `1,200`-step Java+Python control | `0.9275` (`0.9774`) | — | — | — | — | `63.8 MB` |
| **`engram/python-6l` (F16, P2)** | **`0.9600` (`0.9872`)** | `0.3738` | `0.5213` | `21.4 ms` | `161.0 MB` | `53.74 MB` (weights) |

Pooled 5-fold cross-fit over dev+test (`200` positives) puts `engram/python-6l` at **`+3.22` F1 over `2g` (`95% CI [+0.70, +5.98]`)**.

</details>

## Intended Use & Limits

- **In scope**: Python anti-reinvention duplicate checks (`similarity`) and local Python code vector search (`embed`).
- **Out of scope**: Rust, JavaScript, TypeScript, Java, C# (use a language-specific sibling checkpoint).
- **Near-miss sensitivity**: Pooled bi-encoder embeddings do not reliably separate single-token operator/literal edits (`S4` AUC `0.374` historical, `0.599` on suite `2026-12-14b` for v1 and `0.885` for the unreleased v2 checkpoint). At threshold `0.52` the shipped judge labels `97.5%` of `S4` mutants `duplicate` (precision `0.557`), so `P1` alone is a recall instrument there. The single-site AST veto is what makes that band usable: `S4` F1 `0.709 -> 0.974`, MCC `0.302 -> 0.951`.
- **Tokenizer truncation note**: Early `python-6l` tokenizer exports carried a `256`-token truncation entry; ensure `tokenizer/tokenizer.json` has no `truncation` cap when serving at `max_len = 512`.

## Files

| File | Purpose |
| :--- | :--- |
| `model.safetensors` | Per-row INT8 weights (`name.q8` + `name.scale`; norms in F16) |
| `encoder/config.json` | ModernBERT config (`6` layers, `384` hidden, `50,368` vocab) |
| `tokenizer/tokenizer.json` | Byte-level BPE tokenizer |
| `lazy.json` | Runtime manifest (`checkpoint`, `weight_prefix`, `pooling: "mean"`) |
| `recipe.json` | Calibrated decision threshold (`0.5702` for `v3`) |

## Loading

```sh
hf download DMoreQ/engram-judge-python --local-dir ~/.engram/judge/models/python-6l
# ~/.engram/judge/models/index.json:
# {"schema":1,"default":"python","languages":{"python":{"dir":"python-6l","checkpoint":"engram/python-6l-v3","threshold":0.5702,"max_len":512}}}
eg-judge device-info --language python
```
