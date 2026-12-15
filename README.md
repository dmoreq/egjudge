<p align="center">
  <img src="assets/hero.svg" width="100%" alt="engram-judge (eg-judge) — Offline Semantic Judge & ModernBERT Bi-Encoder" />
</p>

[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.90+](https://img.shields.io/badge/rust-1.90%2B-orange.svg)](CONTRIBUTING.md)
[![Offline](https://img.shields.io/badge/runtime-100%25%20offline-success.svg)](SECURITY.md)
[![Compute](https://img.shields.io/badge/device-Metal%20%7C%20CPU-0EA5E9.svg)](docs/usage.md)

Offline semantic judge for `engram`'s gray-zone code similarity and embedding tasks. Single native Rust binary (`eg-judge`), zero network, zero background daemons, zero Python at runtime.

---

## Benchmark Results (`v3` INT8 vs `v2` vs Kaggle LLMs)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-pareto-dark.svg" />
    <img src="assets/bench-pareto-light.svg" width="100%" alt="Pareto Frontier: S1 Semantic F1 vs p50 Latency" />
  </picture>
</p>

Measured on Apple M3 Metal against the zero-leakage frozen Track A suite (`408` pairs: `319` Python, `89` Rust) and a `200`-pair TypeScript holdout. `P1 = cosine * syntax_factor`; `Hybrid = P1 + deterministic single-site veto`.

| Arm | Lang | `S1` F1 (`AUC`) | `S4` Near-Miss F1 | `S5` Boilerplate F1 | p50 Latency | Cost / 1k |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` **v3** (Metal + veto) | Python | `0.995` (`1.000`) | **`1.000`** | **`1.000`** | **`2.4–4.8 ms`** | **`$0.00`** |
| `Hybrid` **v3** (Metal + veto) | Rust | **`1.000`** (`1.000`) | **`1.000`** | **`1.000`** | **`0.9–2.7 ms`** | **`$0.00`** |
| `google/gemini-3-flash-preview` | Py / Rs | `1.000` / `0.983` | `1.000` / `1.000` | `1.000` / `1.000` | `855 / 828 ms` | `$0.13` |
| `anthropic/claude-sonnet-5` | Py / Rs | `1.000` / `0.983` | `1.000` / `1.000` | `1.000` / `1.000` | `906 / 899 ms` | `$0.45` |

- **Key takeaway**: `Hybrid v3` matches frontier LLMs (`0.995–1.000` F1) at **`~350–900×` lower latency** (`0.9–4.8 ms`) and **`$0.00`**, using `27.2 MB` per-row INT8 checkpoints.

<details>
<summary>Full 10-arm benchmark matrix (Track A + TypeScript holdout)</summary>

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

## Evolution (`v1.0` -> `v3`)

<p align="center">
  <img src="assets/evolution-v1-v3.svg" width="100%" alt="engram-judge evolution from v1.0 owl-int4 to v3" />
</p>

## Architecture

<p align="center">
  <img src="assets/architecture-pipeline.svg" width="100%" alt="engram-judge offline inference architecture pipeline" />
</p>

---

## Quick Start

**Requirements**: Rust `1.90+`, Apple Silicon Metal (or CPU), and local checkpoints under `~/.engram/judge/models` (`$EG_ENGRAM_MODELS`).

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

- **CLI, `serve` Pipe, `--stdin` Batch & Calibration Guide**: [docs/usage.md](docs/usage.md)
- **`v3` INT8 Benchmark Report**: [docs/reports/2026-12-16_v3-benchmark-report.md](docs/reports/2026-12-16_v3-benchmark-report.md)
- **Head-to-Head Kaggle LLM Report**: [docs/reports/2026-12-14_kaggle-llm-head-to-head-benchmark.md](docs/reports/2026-12-14_kaggle-llm-head-to-head-benchmark.md)
- **Model Engineering Playbook**: [docs/reports/2026-12-14_model-engineering-playbook.md](docs/reports/2026-12-14_model-engineering-playbook.md)
- **Model Cards**: [Python 6L](docs/models/python-6l.md) | [Rust 6L](docs/models/rust-6l.md) | [TypeScript 6L](docs/models/typescript-6l.md)
- **Changelog & Offline Evaluation Suite**: [CHANGELOG.md](CHANGELOG.md) | [bench/README.md](bench/README.md)

---

## Contributing & License

- See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and [SECURITY.md](SECURITY.md) for reporting vulnerabilities.
- Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
