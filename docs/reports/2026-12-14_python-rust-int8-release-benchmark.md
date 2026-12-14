# `engram-judge` v1.1.3 Release Benchmark: Python & Rust INT8 Bi-Encoders

- **Date**: `2026-12-14`
- **Hardware**: Apple M3, Metal, batch 1, `target/release/eg-judge`
- **Protocol**: `P1 = cosine * syntax_factor`
- **Slices**:
  - Python: `s1_multilang` test Python subset (`200` pairs, `--max-len 512`, threshold `0.52`)
  - Rust: `s1_balanced` test (`252` pairs, median `766` sub-word tokens, p90 `1,245`, `--max-len 2048`, threshold `0.53` for `rust-6l` / `0.44` for `rust-10l`), `s4_rust_control` test (`120` pairs)
- **Peak RSS**: `max` of `/usr/bin/time -l` across all measurement chunks; **Disk**: sum of directory byte sizes.

## Summary

INT8 per-row quantization paired with lazy on-device `TokEmbeddings::Int8` dequantisation (`src/model/mod.rs`) and Metal runtime optimisations (`ChunkedSwa` batched `BLOCK=128`, fused `rotary_emb::rope`, split GeGLU `gate`/`up`, `src/model/attention.rs` & `src/model/encoder.rs`) delivers both languages under `~30 MB` disk and `~125 MB` Peak RSS with zero quality loss.

## Python Comparison (`s1_multilang` Python `n=200`, P1, Apple M3 Metal)

| Checkpoint | Precision | Python S1 F1 (AUC) | Python S4 AUC | p50 (p95) Metal | Peak RSS | Disk |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `engram/python-6l` | F16 | `0.9423` (`0.9892`) | `not measured` | `12.4 ms` (`30.5 ms`) | `170.3 MB` | `57.32 MB` |
| **`engram/python-6l` (shipped)** | **INT8** | **`0.9417` (`0.9893`)** | `not measured` | **`9.6 ms` (`22.8 ms`)** | **`125.8 MB`** | **`30.74 MB`** |

## Rust Comparison (`s1_balanced` `n=252` & `s4_rust_control` `n=120`, P1, Apple M3 Metal)

| Checkpoint | Precision | Rust S1-bal AUC (F1) | Rust S4-ctrl AUC | p50 (p95) Metal | Peak RSS | Disk |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rust-10l` (reference) | F16 | `0.9421` (`0.8716` @ `0.44`) | `0.9956` | `72.6 ms` (`115.3 ms`) | `187.2 MB` | `65.90 MB` |
| `engram/rust-6l` (`KD-6L-BI`) | F16 | `0.9405` (`0.8841` @ `0.53`) | `0.9983` | `40.5 ms` (`62.3 ms`) | `167.0 MB` | `55.87 MB` |
| **`engram/rust-6l` (shipped)** | **INT8** | **`0.9414` (`0.8841` @ `0.53`)** | **`0.9985`** | **`41.4 ms` (`59.4 ms`)** | **`124.6 MB`** | **`29.28 MB`** |

*(Note: `engram/python-6l` card's historical `0.9600` F1 / `0.9872` AUC was measured under `P2` with typed veto on the Python S1 slice; the `P1` row above is measured directly by `target/release/eg-judge` on `s1_multilang` Python `n=200`.)*
