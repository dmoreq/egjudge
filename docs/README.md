# `engram-judge` (`eg-judge`) Documentation Index

Offline semantic judge for `engram` gray-zone code similarity and embedding tasks.

---

## Guides & Reference

| Document | Description |
|---|---|
| **[Usage Guide](usage.md)** | CLI commands (`similarity`, `embed`, `serve`, `languages`, `device-info`), NDJSON protocol, and threshold calibration. |
| **[Bench Suite](../bench/README.md)** | Zero-leakage Track A evaluation suite and reproduction commands. |

---

## Model Cards (`v3` INT8 Checkpoints)

| Model | Language | Details |
|---|---|---|
| **[Python 6L](models/python-6l.md)** | Python | `27.2 MB` INT8 checkpoint, `0.995` S1 F1, `2.4 ms` p50 on Metal |
| **[Rust 6L](models/rust-6l.md)** | Rust | `27.2 MB` INT8 checkpoint, `1.000` S1 F1, `0.9 ms` p50 on Metal |
| **[TypeScript 6L](models/typescript-6l.md)** | TypeScript | `27.2 MB` INT8 checkpoint, `0.995` holdout F1 (`n=200`), `8.7 ms` p50 |

---

## Benchmark & Engineering Reports

- **[v3 Benchmark Report (2026-12-16)](reports/2026-12-16_v3-benchmark-report.md)** — `v3` INT8 Track A + TypeScript holdout results.
- **[Kaggle LLM Head-to-Head (2026-12-14)](reports/2026-12-14_kaggle-llm-head-to-head-benchmark.md)** — Comparison against frontier cloud LLMs (`Claude Sonnet 5`, `Gemini 3 Flash`, `GPT-5.4-nano`, `Granite 4.0`).
- **[Model Engineering Playbook (2026-12-14)](reports/2026-12-14_model-engineering-playbook.md)** — Dataset curation, quantization, and threshold calibration workflow.

---

## Policies & Changelog

- **[Changelog](../CHANGELOG.md)** — Release history and checkpoint upgrades.
- **[Security Policy](../SECURITY.md)** — Offline execution model, bounded stdin, and vulnerability reporting.
- **[Contributing](../CONTRIBUTING.md)** — MSRV 1.90, formatting, clippy, and test gates.
