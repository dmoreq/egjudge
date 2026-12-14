---
language: code
license: apache-2.0
tags: [code, clone-detection, bi-encoder, modernbert, python, engram]
metrics: [f1]
model-index:
  - name: engram-python-6l
    results:
      - task: {type: text-classification}
        dataset: {name: engram-python-s1, type: custom}
        metrics:
          - {type: f1, value: 0.96}
---

# engram/python-6l: Python code duplicate bi-encoder

Offline-first ModernBERT bi-encoder for Python duplicate detection. Runs entirely locally through
[`engram-judge`](https://github.com/dmoreq/engram-judge): no Python, no network, no daemon.

Trained on Python pairs only. One checkpoint per language is the deployment model: this repository
is the `python` entry of a language registry, so adding Rust or JavaScript later means adding a
sibling checkpoint, not retraining this one.

## Model details

| Property | Value |
| --- | --- |
| Architecture | ModernBERT bi-encoder, 6 layers, 384 hidden, 6 heads, mean pooling |
| Precision | INT8 (per-row `.q8`, lazy on-device embedding dequant) |
| Disk | 30.7 MB |
| Vocabulary | 50,368 (byte-level BPE, shared with the `2g` base) |

## Measured quality

Frozen slices, threshold fitted on the dev split per language, typed veto applied (P2).

| Slice | Language | F1 | AUC |
| --- | --- | ---: | ---: |
| S1 semantic duplicate | Python | **0.9600** | 0.9872 |
| S4 near-miss | Python | — | 0.3738 |
| S4 near-miss | Rust (regression check) | — | 0.5213 |

Reference points on the same slices: 10-layer `2g` scores 0.9208 Python S1 (AUC 0.9824); a matched
1,200-step control trained on the old Java+Python mix scores 0.9275. Pooled 5-fold over dev+test
(200 positives) puts this model at **+3.22 F1 over `2g`, 95% CI [+0.70, +5.98]**.

## Performance

| Property | Value |
| --- | --- |
| p50 | 9.6 ms per pair (Apple Metal, batch 1, `s1_multilang` Python `n=200`) |
| p95 | 22.8 ms |
| Peak RSS | 125.8 MB |
| `s1` AUC / F1 (`P1`, `t=0.52`) | 0.9893 / 0.9417 |

## Intended use

- Deciding whether two Python snippets are the same function (anti-reinvention check).
- Embedding Python code for local similarity search.

Out of scope: Rust, JavaScript, TypeScript, Java, C#. Serve a sibling checkpoint for those, or the
superseded `owl-int4` multi-language release.

## Files

| File | Purpose |
| --- | --- |
| `model.safetensors` | INT8 weights (`name.q8` + `name.scale`; norms in F16) |
| `encoder/config.json` | ModernBERT config (6 layers, 384 hidden, 50,368 vocab) |
| `tokenizer/tokenizer.json` | byte-level BPE |
| `lazy.json` | checkpoint label read by `eg-judge` |
| `recipe.json` | decision threshold fitted on the Python dev split |

## Loading

```sh
hf download DMoreQ/engram-judge-python --local-dir ~/.engram/judge/models/python-6l
# ~/.engram/judge/models/index.json
# {"schema":1,"default":"python","languages":{"python":{"dir":"python-6l",
#  "checkpoint":"engram/python-6l","threshold":0.52}}}
eg-judge device-info --language python
```
