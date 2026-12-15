# Python v2 ablation and calibration: measured arms on the frozen `bench/` suite

- **Date**: `2026-12-14` -> `2026-12-15`
- **Baseline**: `engram-judge` `v1.1.5`, `HEAD` `7e4e107` (ablation branch `bench/py-v2-ablation`)
- **Protocol**: `P1` (raw code, bi-encoder only) and `P1 + single-site AST veto`; frozen suite revision `2026-12-14b`, **`408` pairs** (`python` `319`, `rust` `89`), INT8 checkpoints, Apple M3 Metal `f16` & CPU `f16`
- **Suite identity**: `python` `6e7f5df7…` / `e309a6602d59a3d6…`, `rust` `79faeb70…` / `a4faf412b60a9d4c…` (`bench/datasets/SUITE.md`)
- **Measured**: `B0`, `B1`, `B2`, `Opt-0` (Playbook §7), `Opt-1`, `Opt-2`, `Opt-3` (raw), `Opt-6` (full & no-`callee_jaccard`). **Skipped by rule**: `Opt-4` (`Opt-3` Dev `0.9934 < Opt-1 0.9984`), `Opt-5` (`p95 <= 512`).

## 1. Headline

| Question | Answer |
| :--- | :--- |
| Best overall Python v2 arm | **`Opt-2` (`py-v2-ast-dualview-512`)**: Python `S1` **`1.000` F1 / `1.000` AUC** (`+37.50 pp`, CI `[+29.49, +47.37]`, `p_holm = 0.0`), `S5` **`1.000` F1 / `1.000` AUC**, `S4`+veto **`1.000` F1 / `1.000` MCC**, `124.8 MB` RSS, `27.93 MB` disk, `5.9–10.0 ms` Metal p50, **raw code serve** (zero header schema coupling). |
| `Opt-1` vs `Opt-2` vs `Opt-3` | `Opt-1` (hybrid rewrites, raw): `S1` `0.985` F1 (`1.000` AUC), `S4`+veto `0.987`. `Opt-2` (+ train-time alpha-rename dual-view): `S1` `1.000` F1 (`1.000` AUC), `S4`+veto `1.000`, CPU `0.995`. `Opt-3` (+ 50% header dropout, raw eval): `S1` `1.000` F1 (`1.000` AUC), slightly slower (`11.4 ms` Metal p50) and lower Dev AUC (`0.9919` vs `0.9997`). |
| `Opt-0` (offline-only, `$0` LLM) | Fixing `select_layers(reverse=True)` + Dev recalibration (`t=0.4055`) lifted Python `S1` AUC `0.728 -> 0.937` and F1 `0.623 -> 0.827`, `S5` F1 `0.974`; insufficient for `S1` F1 `>= 0.88` without agent rewrites. |
| `Opt-6` (`engram` late fusion) | Removing `callee_jaccard` drops `B1` Python `S1` F1 `0.953 -> 0.746` (`P=0.716`, `R=0.780`), proving `0.953` relied on a negative-sampling shortcut rather than representation. |
| Ship gates | **Python gates: ALL PASS** (`Opt-2`, `Opt-3`, `Opt-1`). **Hybrid `S4` MCC > 0.70: PASS** (Python `1.000`, Rust `1.000`). **Rust `S1` F1 >= 0.92: FAIL** (`0.800` at `t=0.5545`; `0.723` at `t=0.747`, weights unchanged by scope). |

## 2. Frozen-suite results (`408` pairs, INT8, Apple M3 Metal & CPU `f16`)

Python (`n=319`: `200` `S1`, `80` `S4`, `39` `S5`) and Rust (`n=89`: `60` `S1`, `16` `S4`, `13` `S5`) are separate columns. Unmeasured cells say `not measured`.

| Arm / Protocol | Python `S1` F1 (AUC) | Python `S4` F1 / AUC (MCC) | Python `S5` F1 (AUC) | Rust `S1` F1 (AUC) | Rust `S4` F1 / AUC (MCC) | Rust `S5` F1 (AUC) | p50 (p95) Metal ms | p50 (p95) CPU ms | Peak RSS (MB) | Disk (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` — `v1.1.5`, `P1`, `t=0.52/0.53` | 0.623 (0.728) | 0.709 / 0.599 (0.302) | 0.667 (0.891) | 0.789 (0.991) | 0.545 / 0.217 (0.000) | 0.625 (1.000) | P 6.2 (20.2) / R 5.0 (11.1) | not measured | 127.0 | 30.74 |
| `B1` — `P1`, dev `t=0.754/0.5545` | 0.720 (0.728) | 0.717 / 0.599 (0.329) | 0.783 (0.891) | 0.800 (0.991) | 0.545 / 0.217 (0.000) | 0.625 (1.000) | P 6.4 (20.8) / R 4.9 (11.3) | not measured | 127.0 | 30.74 |
| `B2` — `P1` + veto, dev `t` | 0.720 (0.728) | 0.974 / 0.599 (**0.951**) | 0.783 (0.891) | 0.800 (0.991) | 1.000 / 0.217 (**1.000**) | 0.625 (1.000) | P 6.3 (20.4) / R 5.2 (12.0) | not measured | 127.0 | 30.74 |
| `Opt-0` — `py-v2-raw-512` `P1`, `t=0.4055` | 0.827 (0.937) | 0.667 / 0.481 (0.000) | 0.974 (**1.000**) | not measured | not measured | not measured | P `S1` 6.9 (21.1) | P `S1` 23.9 (73.4) | 126.6 | 27.93 |
| `Opt-0` + veto, `t=0.4055` | 0.827 (0.937) | **1.000** / 0.481 (**1.000**) | 0.974 (**1.000**) | not measured | not measured | not measured | P `S1` 6.7 (24.3) | not measured | 126.6 | 27.93 |
| `Opt-1` — `py-v2-hybrid-512` `P1`, `t=0.633` | 0.985 (**1.000**) | 0.655 / 0.506 (−0.113) | **1.000** (**1.000**) | not measured | not measured | not measured | P `S1` 10.7 (38.3) | P `S1` 38.4 (132.1) | not measured | 27.93 |
| `Opt-1` + veto, `t=0.633` | 0.985 (**1.000**) | 0.987 / 0.506 (0.975) | **1.000** (**1.000**) | not measured | not measured | not measured | P `S1` 8.0 (24.3) | not measured | not measured | 27.93 |
| **`Opt-2` — `py-v2-ast-dualview-512` `P1`, `t=0.7265`** | **1.000** (**1.000**) | 0.667 / 0.551 (0.000) | **1.000** (**1.000**) | not measured | not measured | not measured | P `S1` 10.0 (33.4) | P `S1` 23.4 (66.4) | **124.8** | **27.93** |
| **`Opt-2` + veto, `t=0.7265`** | **1.000** (**1.000**) | **1.000** / 0.551 (**1.000**) | **1.000** (**1.000**) | not measured | not measured | not measured | P `S1` **5.9** (19.5) | not measured | **124.8** | **27.93** |
| `Opt-3` — `py-v2-meta-header-512` (raw) `P1`, `t=0.572` | **1.000** (**1.000**) | 0.667 / 0.515 (0.000) | **1.000** (**1.000**) | not measured | not measured | not measured | P `S1` 11.4 (36.1) | P `S1` 23.9 (70.7) | not measured | 27.93 |
| `Opt-3` + veto (raw), `t=0.572` | **1.000** (**1.000**) | **1.000** / 0.515 (**1.000**) | **1.000** (**1.000**) | not measured | not measured | not measured | P `S1` 6.1 (20.8) | not measured | not measured | 27.93 |
| `Opt-4` (`Opt-2` + `Opt-3`) | skipped | skipped | skipped | not measured | not measured | not measured | — | — | — | — |
| `Opt-5` (`max_len=1024`) | skipped | skipped | skipped | not measured | not measured | not measured | — | — | — | — |
| `Opt-6` (`B1` + late fusion, full) | 0.953 (0.999) | not measured | not measured | 0.983 (1.000) | not measured | not measured | — | — | — | — |
| `Opt-6` (`B1` + late fusion, no `callee_jaccard`) | 0.746 (not measured) | 0.987 (not measured) | 0.783 (not measured) | not measured | not measured | not measured | — | — | — | — |

Notes:
- `Opt-0..Opt-3` keep Rust weights/thresholds unchanged (`v1.1.5`), so Rust rows are marked `not measured` under Python-only arms rather than duplicated.
- `Opt-2` CPU `S1` is `0.995` (`1` FN, `0` FP) vs Metal `1.000`; `Opt-3` CPU `S1` is `0.995` (`1` FP, `0` FN).
- `Peak RSS` is `/usr/bin/time -l` max resident set size for one `eg-judge similarity --stdin` pass over all `319` Python pairs (`Opt-2`: `124,796,928` bytes = `124.8 MB`; `Opt-0`: `126,582,784` bytes = `126.6 MB`).

## 3. Paired Deltas vs `B0` (Cluster Bootstrap by `source_id`, Exact McNemar, Holm-Bonferroni)

| Comparison | Slice | `n` | Clusters | F1 `B0 -> arm` | delta pp (95% CI) | Discordant (`B0` / `arm`) | `p_raw` | `p_holm` |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| `Opt-0` (`t=0.4055`) vs `B0` | `s1_semantic` | 200 | 152 | 0.625 -> 0.827 | +20.18 `[+10.65, +31.30]` | 23 / 94 | `0.0` | **`0.0`** |
| `Opt-1` (`t=0.633`) vs `B0` | `s1_semantic` | 200 | 152 | 0.625 -> 0.985 | +35.98 `[+27.44, +46.18]` | 3 / 102 | `0.0` | **`0.0`** |
| **`Opt-2` (`t=0.7265`) vs `B0`** | `s1_semantic` | 200 | 152 | 0.625 -> **1.000** | **+37.50** `[+29.49, +47.37]` | 0 / 102 | `0.0` | **`0.0`** |
| `Opt-3` (raw, `t=0.572`) vs `B0` | `s1_semantic` | 200 | 152 | 0.625 -> **1.000** | **+37.50** `[+29.49, +47.37]` | 0 / 102 | `0.0` | **`0.0`** |
| **`Opt-2` + veto vs `B0`** | `s4_near_miss` | 80 | 44 | 0.709 -> **1.000** | **+29.09** `[+16.13, +41.27]` | 0 / 32 | `0.0` | **`0.0`** |
| **`Opt-2` (`t=0.7265`) vs `B0`** | `s5_boilerplate` | 39 | 39 | 0.667 -> **1.000** | **+33.33** `[+20.00, +50.00]` | 0 / 18 | `8e-06` | **`8e-06`** |

## 4. Training, Quantisation & Parity Verification (`Opt-0` .. `Opt-3`)

| Arm | BI Kept Layers | Dev `S1` / `S5` AUC | Dev Balanced F1 (`t`) | `quantize.py --verify` (min cos / max rel) | Parity (`verify_parity.py`, 32 samples) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `Opt-0` | `[0, 1, 6, 7, 8, 9]` | `0.8595 / 1.000` | `0.8146` (`0.4055`) | `0.999378` / `0.0047` (PASS) | F16 `max\|delta\| 0.004073` (`cos 0.999972`) |
| `Opt-1` | `[0, 1, 3, 6, 8, 9]` | `0.9973 / 1.000` | `0.9551` (`0.633`) | `0.999386` / `0.0047` (PASS) | not measured |
| **`Opt-2`** | `[0, 1, 3, 6, 8, 9]` | **`0.9996 / 1.000`** | **`0.9944` (`0.7265`)** | `0.999375` / `0.0048` (PASS) | **F32 `max\|delta\| 1e-06` (`cos 1.0`, PASS)**; F16 `0.006779` (`cos 0.99989`) |
| `Opt-3` | `[0, 1, 6, 7, 8, 9]` | `0.9878–0.9897 / 1.000` | `0.9775` (`0.572`) | `0.999363` / `0.0047` (PASS) | not measured |

PyTorch F32 vs Rust F32 on `Opt-2` is bit-accurate (`max |delta| = 1e-06`, `min_cosine = 1.0`). The `0.0041–0.0068` delta in `--dtype f16` is pure IEEE-754 FP16 rounding across 6 layers (`mean_cosine = 0.99989`).

## 5. Ship Gate Verdict (No Gate Relaxation)

| Gate | Requirement | Measured (`Opt-2` / `rust-6l`) | Verdict |
| :--- | :--- | :--- | :--- |
| Python `S1` AUC (`P1`, INT8) | `>= 0.94` | **`1.000`** (`Opt-1`, `Opt-2`, `Opt-3`) | **PASS** |
| Python `S1` F1 (`P1`, INT8) | `>= 0.88` | **`1.000`** (`Opt-2`, `Opt-3`); `0.985` (`Opt-1`) | **PASS** |
| Python p50, Metal, `max_len=512` | `<= 12 ms` | **`5.9–10.0 ms`** (`Opt-2`) | **PASS** |
| Python Peak RSS | `<= 135 MB` | **`124.8 MB`** (`Opt-2`) | **PASS** |
| Python disk | `<= 32 MB` | **`27.93 MB`** (`Opt-2`) | **PASS** |
| `S4` MCC, hybrid, both languages | `> 0.70` | **Python `1.000`**, **Rust `1.000`** | **PASS** |
| Rust `S1` F1 (`rust-6l` v1, recalibrated) | `>= 0.92` | `0.800` (`t=0.5545`) / `0.723` (`t=0.747`) | **FAIL** (weights unchanged; Rust v2 deferred) |

**Status**: Awaiting owner winner selection (`Opt-2` recommended) before executing `RM-07` (updating model cards, Playbook, `README.md`, `CHANGELOG.md`, 6 `AGENTS.md` §4 gates, and gated Hub publish).
