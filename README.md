<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg" />
    <img src="assets/hero.svg" width="100%" alt="engram-judge (eg-judge) — Offline Semantic Judge & ModernBERT Bi-Encoder" />
  </picture>
</p>

<p align="center">
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue.svg" alt="License" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/rust-1.90%2B-orange.svg" alt="Rust 1.90+" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/runtime-100%25%20offline-success.svg" alt="100% Offline" /></a>
  <a href="docs/usage.md"><img src="https://img.shields.io/badge/device-Metal%20%7C%20CPU-0EA5E9.svg" alt="Metal | CPU" /></a>
</p>

<p align="center">
  <strong>Offline semantic judge &amp; multi-task Matryoshka encoder for <code>engram</code>.</strong><br/>
  In-process Rust library (<code>engram-judge-core</code> + <code>engram-judge::JudgeEngine</code>) &amp; standalone CLI (<code>eg-judge</code>) &middot; Zero network &middot; Zero Python at runtime
</p>

<p align="center">
  <a href="#benchmark-results">Benchmarks</a> &middot;
  <a href="#evolution--architecture">Architecture</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#documentation">Documentation</a>
</p>

---

| Frontier Accuracy (`0.995–1.000` F1) | Sub-5ms Local Inference (`0.9–4.8 ms`) | Zero API Cost (`$0.00` · `27.2 MB`) |
|---|---|---|
| Matches `Claude Sonnet 5` and `Gemini 3 Flash` on frozen Track A (`408` Py/Rs pairs) and TypeScript holdout (`0.995` F1). | Apple M3 Metal acceleration with persistent NDJSON `serve` pipe and deterministic single-site behavioral veto. | Compact per-row INT8 Safetensors checkpoints run 100% offline with zero external tokens or rate limits. |

---

## Benchmark Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-pareto-dark.svg" />
    <img src="assets/bench-pareto-light.svg" width="100%" alt="Pareto Frontier: S1 Semantic F1 vs p50 Latency" />
  </picture>
</p>

- **`350–900×` lower latency than cloud LLMs**: `0.9–4.8 ms` (`Hybrid v3` on Metal) vs `828–2,990 ms` API calls, at **`$0.00 / 1k`**.
- **Perfect near-miss clone precision (`S4 = 1.000`)**: Deterministic single-site veto lifts `S4` from `0.667` -> `1.000` (Python) and `0.545` -> `1.000` (Rust).
- **Compact & cross-language**: `27.2 MB` per-row INT8 checkpoints across Python (`0.995` F1), Rust (`1.000` F1), and TypeScript (`0.995` holdout F1, `8.7 ms`).

<details>
<summary>Full 10-arm benchmark matrix (Track A 408 pairs + TypeScript 200-pair holdout)</summary>

| Arm | Lang | `S1` Semantic F1 (`AUC`) | `S4` Near-Miss F1 | `S5` Boilerplate F1 | p50 Latency | Disk | Cost / 1k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eg-judge` **v3** (INT8, `P1`) | Python | `0.995` (`1.000`) | `0.667` | **`1.000`** | **`2.4 ms`** | `27.2 MB` | `$0.00` |
| `Hybrid` **v3** (Metal + veto) | Python | `0.995` (`1.000`) | **`1.000`** | **`1.000`** | `2.4–4.8 ms` | `27.2 MB` | `$0.00` |
| `eg-judge` **v3** (INT8, `P1`) | Rust | **`1.000`** (`1.000`) | `0.545` | **`1.000`** | **`0.9 ms`** | `27.2 MB` | `$0.00` |
| `Hybrid` **v3** (Metal + veto) | Rust | **`1.000`** (`1.000`) | **`1.000`** | **`1.000`** | `0.9–2.7 ms` | `27.2 MB` | `$0.00` |
| `eg-judge` **v3** (INT8, `P1`) | TypeScript | **`0.995`** (`n=200`) | — | — | **`8.7 ms`** | `27.2 MB` | `$0.00` |
| `eg-judge` `v2` (INT8, `P1`) | Py / Rs | `1.000` / `0.966` | `0.667` / `0.545` | `1.000` / `1.000` | `3.2 / 1.1 ms` | `27.9 MB` | `$0.00` |
| `ibm/granite-4.0-h-small` | Py / Rs | `0.874` / `0.921` | `0.727` / `0.632` | `0.884` / `1.000` | `2,990 / 2,429 ms` | API | `~$0.00` |
| `anthropic/claude-sonnet-5` | Py / Rs | `1.000` / `0.983` | `1.000` / `1.000` | `1.000` / `1.000` | `906 / 899 ms` | API | `$0.45` |
| `google/gemini-3-flash-preview` | Py / Rs | `1.000` / `0.983` | `1.000` / `1.000` | `1.000` / `1.000` | `855 / 828 ms` | API | `$0.13` |
| `openai/gpt-5.4-nano` | Py / Rs | `0.990` / `0.983` | `0.963` / `0.923` | `1.000` / `1.000` | `1,063 / 946 ms` | API | `$0.06` |

</details>

---

## Evolution & Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/evolution-v1-v3-dark.svg" />
    <img src="assets/evolution-v1-v3.svg" width="100%" alt="engram-judge evolution from v1.0 owl-int4 to v3" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-pipeline-dark.svg" />
    <img src="assets/architecture-pipeline.svg" width="100%" alt="engram-judge offline inference architecture pipeline" />
  </picture>
</p>

---

## Quick Start

```sh
cargo install --path . --locked
eg-judge languages
eg-judge similarity --language rust \
  --text-a "fn total(x: &[i32]) -> i32 { x.iter().sum() }" \
  --text-b "fn sum_all(arr: &[i32]) -> i32 { let mut s = 0; for v in arr { s += v; } s }"
```

```json
{"language":"rust","decision":"duplicate","similarity":0.868,"threshold":0.666,"latency_ms":2.7,"device":"metal"}
```

---

## Documentation

| Guide / Report | Details |
|---|---|
| **[Documentation Index](docs/README.md)** | Full map of guides, model cards, and reports. |
| **[Usage Guide](docs/usage.md)** | CLI, `serve` NDJSON pipe, `--stdin` batch, and calibration. |
| **[`v3` INT8 Benchmark Report](docs/reports/v3-benchmark-report.md)** | Frozen Track A + TypeScript holdout evaluation. |
| **[Head-to-Head Kaggle LLM Report](docs/reports/llm-head-to-head-benchmark.md)** | Comparison vs frontier cloud LLMs. |
| **[Model Engineering Playbook](docs/reports/model-engineering-playbook.md)** | Dataset curation, quantization, and calibration workflow. |
| **[Model Cards](docs/models/python-6l.md)** | [Python 6L](docs/models/python-6l.md) · [Rust 6L](docs/models/rust-6l.md) · [TypeScript 6L](docs/models/typescript-6l.md) |
| **[Policies & Changelog](CHANGELOG.md)** | [Changelog](CHANGELOG.md) · [Bench Suite](bench/README.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md) |

---

## Research & Foundations

- **ModernBERT (`ettin-encoder-32m`)**: Distilled via Block-Influence layer selection into 6-layer per-language INT8 bi-encoders (`27.2 MB` per language).
- **RepoReuse ([arXiv:2609.35357](https://arxiv.org/abs/2609.35357)) & BigCloneBench**: Motivates gray-zone semantic clone arbitration paired with deterministic single-site behavioral veto (`S4 = 1.000`).

---

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
