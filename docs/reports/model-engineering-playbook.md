# `engram-judge` Model Engineering Playbook (v1.0.0 -> v1.1.6)

- **Date**: `2026-12-15`
- **Repository**: `engram-judge` `v1.1.6` (`bench/py-v2-ablation` -> `chore/release-v1.1.6`)
- **Hardware**: Apple M3 (Metal, batch 1, `target/release/eg-judge`), Colab T4, RTX PRO 6000 Blackwell (96 GB)
- **Protocols**:
  - `P1` (shipped runtime): `cosine(a, b) * syntax_factor(a, b)` with no typed veto.
  - `P2` (historical study): `P1` plus deterministic typed operator/literal veto (`engram` pre-filter diagnostic).
- **Measurements**: Peak RSS is `max` of `/usr/bin/time -l` across all measurement chunks; Disk is the sum of checkpoint directory bytes.

## TL;DR

`engram-judge` evolved from a monolithic 12-layer Java INT4 bi-encoder (`owl-int4`: `85.4 MB` disk, `133.0 ms` p50, `708–1579 MB` RSS) to a per-language registry of 6-layer (`6l`) per-row INT8 bi-encoders (`engram/python-6l` v2: `27.93 MB`, `10.0 ms` p50, `124.8 MB` RSS, `1.000` AUC / `1.000` F1 on `bench/`; `engram/rust-6l` v2: `27.93 MB`, `5.35 ms` p50 Metal S1, `118.8 MB` RSS, `1.000` AUC / `0.966` F1 on `bench/`). For `v1.1.7` (`v3` checkpoints, `embed_cache`, and batched forward pass), see [`v3-benchmark-report.md`](v3-benchmark-report.md).

Three engineering levers drove the outcome: isolating training per language, fixing length-confounded evaluation plus context-window truncation (`+0.2939` Rust AUC), and pairing batched Metal sliding-window SDPA with lazy on-device INT8 embedding dequantisation.

---

## 1. Cross-Arm Evolution Summary

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/model-compression-dark.svg" />
    <img src="../../assets/model-compression-light.svg" width="100%" alt="Checkpoint compression and speedup from v1 to v3" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/evolution-v1-v3-dark.svg" />
    <img src="../../assets/evolution-v1-v3.svg" width="100%" alt="engram-judge evolution from v1.0 to v3" />
  </picture>
</p>

```mermaid
flowchart LR
    D[Clean Pairs + AST/LLM Rewrites] --> T[BI-Selected 6L ModernBERT]
    T --> Q[Per-Row INT8 Quantization]
    Q --> C[Dev Threshold Calibration]
    C --> G[Frozen Track A + Metal Gate]
```

### 1.1 Shipped Runtime Protocol (`P1`, Apple M3 Metal, Batch 1)

Slices: Python `s1_multilang` Python subset (`n=200`, `--max-len 512`, `t=0.52`); Rust `s1_balanced` test (`n=252`, median `766` sub-word tokens, p90 `1,245`, `--max-len 2048`) and `s4_rust_control` test (`n=120`).

| Checkpoint / Arm | Precision | Python S1 F1 (AUC) | Python S4 AUC | Rust S1-bal AUC (F1) | Rust S4-ctrl AUC | p50 (p95) Metal | Peak RSS | Disk |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `engram/python-6l` | F16 | `0.9423` (`0.9892`) | `0.578` (v1.1.5 suite, `n=80`) | `out of scope` | `out of scope` | `12.4 ms` (`30.5 ms`) | `170.3 MB` | `57.32 MB` |
| **`engram/python-6l` v2 (shipped)** | **INT8** | **`1.000` (`1.000`, `bench/`)** | `0.551` (`1.000` Hybrid, `n=80`) | `out of scope` | `out of scope` | **`10.0 ms`** (`33.4 ms`) | **`124.8 MB`** | **`27.93 MB`** |
| `engram/python-6l` (v1) | INT8 | `0.9417` (`0.9893`, `s1_multilang`) | `0.578` (`bench/`, `n=80`) | `out of scope` | `out of scope` | `9.6 ms` (`22.8 ms`) | `125.8 MB` | `30.74 MB` |
| `rust-10l` (reference) | F16 | `out of scope` | `out of scope` | `0.9421` (`0.8716` @ `0.44`) | `0.9956` | `72.6 ms` (`115.3 ms`) | `187.2 MB` | `65.90 MB` |
| `engram/rust-6l` (`KD-6L-BI`) | F16 | `out of scope` | `out of scope` | `0.9405` (`0.8841` @ `0.53`) | `0.9983` | `40.5 ms` (`62.3 ms`) | `167.0 MB` | `55.87 MB` |
| **`engram/rust-6l` v2 (shipped)** | **INT8** | `out of scope` | `out of scope` | **`1.000` (`0.966`, `bench/` S1)** | `1.000` (Hybrid S4, `n=16`) | **`5.35 ms`** (`11.61 ms`) | **`118.8 MB`** | **`27.93 MB`** |
| `engram/rust-6l` (v1) | INT8 | `out of scope` | `out of scope` | `0.9414` (`0.8841` @ `0.53`) | `0.9985` | `41.4 ms` (`59.4 ms`) | `124.6 MB` | `29.28 MB` |
| `A1 KD2-4L-Global` (Wave 2) | F16 | `out of scope` | `out of scope` | `0.9056` (`not measured`) | `1.0000` | `20.9 ms` (`32.9 ms`) | `156.8 MB` | `50.9 MB` |
| `A2 KD2-Minitron-6L-256H` | F16 | `out of scope` | `out of scope` | `0.9015` (`not measured`) | `1.0000` | `22.0 ms` (`32.6 ms`) | `131.3 MB` | `34.6 MB` |
| `A3 KD2-6L-BI-W384` | F16 | `out of scope` | `out of scope` | `0.9265` (`not measured`) | `1.0000` | `37.2 ms` (`56.6 ms`) | `163.4 MB` | `53.2 MB` |
| `A4 KD2-6L-BI-Ctrl` (dual-KD+norm) | F16 | `out of scope` | `out of scope` | `0.9359` (`not measured`) | `0.9897` | `38.3 ms` (`58.0 ms`) | `168.8 MB` | `55.9 MB` |
| `A5 KD2-6L-BI-NoNorm` | F16 | `out of scope` | `out of scope` | `0.9372` (`not measured`) | `0.9936` | `45.9 ms` (`68.7 ms`) | `168.9 MB` | `55.9 MB` |

### 1.2 Historical Development Protocol (`P2` / Multilingual Era)

<details>
<summary>Expand historical P2 &amp; multilingual study table (7 rows)</summary>

`P2` results below are strictly separated from `P1` because they include a typed operator/literal veto (`engram` pre-filter) or superseded multilingual slices.

| Checkpoint / Arm | Precision | Python S1 F1 (AUC) | Python S4 F1 (AUC) | Rust S4 F1 (AUC) | p50 Metal | Peak RSS | Disk | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `owl-int4` (12L, 768H, BCB Java) | INT4-g64 | `0.6355` (`0.6911`) | `0.8067` (`0.3995`) | `0.7723` (`0.4180`) | `129.2 ms` | `707.8 MB` | `85.0 MB` | Superseded (`v1.0`) |
| `2g` (10L, 384H, Java+Python) | F16 | `0.9208` (`0.9829`) | `0.8067` (`0.3456`) | `0.8269` (`0.5859`) | `31.7 ms` | `180.3 MB` | `64.2 MB` | Superseded (`2g`) |
| `engram/python-6l` (dev P2) | F16 | **`0.9600` (`0.9872`)** | — (`0.3738`) | — (`0.5213`) | `21.4 ms` | `161.0 MB` | `53.74 MB` (weights) | Upgraded to INT8 |
| `2c-int4` (QAT, 32M) | INT4 | `0.7697` (old S1) | `0.7127` (old S4) | `not measured` | `41.3 ms` | `283.0 MB` | `20.5 MB` | Rejected (RSS spike) |
| `blink-code-16M` (static) | INT8 | `0.7647`–`0.8009` | — | — (`0.16`–`0.31`) | `not measured` | `not measured` | `62.6 MB` | Closed (order-blind) |
| `Qwen3-Embedding-0.6B` (ref) | F16 | `0.9697` (`0.9975`) | — (`0.4522`) | `0.7778` (`0.4237`) | `87.9 ms` (T4) | `not measured` | `not measured` | Reference ceiling |
| `jina-code-embeddings-0.5b` | F16 | `not measured` | `not measured` | Rust S1 `0.9612` (`0.9931`) | `not measured` | `not measured` | `not measured` | Rejected (`cc-by-nc-4.0`) |

</details>

---

### 1.3 Head-to-Head vs Kaggle Frontier & Open-Weights LLMs (v1.1.5)

Zero-leakage suite: `cattrs` + `requests` (Python, `n=100` `S1`), `clap` + `ripgrep` (Rust, `n=60` `S1`); executable ground truth; five proxy models (the sixth, `qwen3-next-80b`, is unavailable on this proxy). `P1` is the shipped protocol; `Hybrid` adds a deterministic single-site operator/literal veto.

| Arm | Python `S1` F1 (AUC) | Rust `S1` F1 (AUC) | Python `S4` F1 | Rust `S4` F1 | p50 Metal | $/1k pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eg-judge` INT8, `P1`, Metal | `0.662` (`0.824`) | `0.789` (`0.991`) | `0.708` | `0.462` | `6.6 ms` / `4.8 ms` | `0.00` |
| `eg-judge` INT8, `P1`, CPU | `0.662` (`0.824`) | `0.789` (`0.991`) | `0.708` | `0.462` | `24.0 ms` / `18.5 ms` | `0.00` |
| `Hybrid` (Metal + veto) | `0.662` (`0.824`) | `0.789` (`0.991`) | **`0.976`** | `0.667` | `6.8 ms` / `5.9 ms` | `0.00` |
| `claude-sonnet-5` (`LLM-Direct`) | `1.000` (`1.000`) | `0.983` (`1.000`) | `1.000` | `1.000` | `906 ms` / `899 ms` | `0.45` |
| `gemini-3-flash` (`LLM-Direct`) | `1.000` (`1.000`) | `0.983` (`1.000`) | `1.000` | `1.000` | `855 ms` / `828 ms` | `0.13` |
| `gemini-3.1-flash-lite` (`LLM-Direct`) | `0.969` (`1.000`) | `0.947` (`1.000`) | `1.000` | `0.923` | `979 ms` / `906 ms` | `0.07` |
| `gpt-5.4-nano` (`LLM-Direct`) | `0.990` (`0.954`) | `0.983` (`0.956`) | `0.963` | `0.923` | `1063 ms` / `946 ms` | `0.04` |
| `gpt-oss-120b` (`LLM-Direct`) | `0.990` (`0.422`) | `0.983` (`0.364`) | `1.000` | `0.923` | `544 ms` / `493 ms` | `0.06` |

Reading: frontier LLMs separate `S1` pairs almost perfectly at `800–1100 ms`/pair and a non-zero price; `P1` matches them on `S1` recall (`0.92–1.00`) at `~5–7 ms`/pair and `$0`, at lower precision. On the `S4` near-miss band `P1` collapses to an all-`duplicate` verdict (Python `F1 0.708`, Rust `0.462`, every mutant scored above the threshold) while the LLMs stay at `F1 0.92–1.00`; the deterministic single-site veto is what recovers `P1` precision (`0.976` Python, `0.667` Rust) without an API call. `gpt-oss` AUC below `0.5` on `S1` reflects an inverted/uninformative `score` field, not inverted decisions: its F1 is `0.99`. Full matrices, CIs, McNemar, symmetry, repeatability, and self-preference audit: [`llm-head-to-head-benchmark.md`](llm-head-to-head-benchmark.md).

## 2. Architecture Pivot: Monolithic Multilingual -> Per-Language Registry

Early releases served one shared multilingual checkpoint (`owl-int4` on Java BigCloneBench; then `2g` at 10 layers / 384 hidden / 576 intermediate trained on Java+Python). Multilingual training created two structural conflicts:

1. **Cross-language interference**: Dropping Java and training `2g` on Python-only pairs (`1,200` steps) raised Python S1 F1 by `+3.02` to `+4.24` points (8L) and `+3.22` points (`95% CI [+0.70, +5.98]`, 5-fold pooled over 200 positives) at 6 layers (`python-6l`). A matched `1,200`-step Java+Python control gained only `+0.61` (`95% CI [-1.81, +2.96]`).
2. **Sequence length mismatch**: Python functions fit comfortably within `512` tokens, while Rust functions (macro-heavy, explicit types, traits) have a `766`-token median and `1,245`-token p90.

`v1.1.2` replaced the single-model assumption with `index.json` (`src/languages.rs`), mapping each language to its own directory, calibrated threshold, and default `max_len`. One `serve` coprocess routes per-request `"language"` fields across all installed checkpoints using a bounded 2-slot LRU cache (`Encoders`).

---

## 3. Data & Evaluation Engineering (The `+0.29` AUC Breakthrough)

Initial Rust training on `jhu-clsp/ettin-encoder-32m` appeared stuck at `0.53–0.58` AUC. Three diagnostic findings unlocked `0.9594` pooled AUC (`0.9420` test AUC):

1. **Length-Confounded Evaluation (`corr = -0.371`)**: On the original `s1_rust_semantic` (`725` pairs), a pure length heuristic reached `0.6997` AUC, inverting model rankings (`CS32` `0.5814` vs `R2` `0.5498`). Rebalancing buckets into `s1_balanced` (`502` pairs, `252` test) dropped the length baseline to `0.5203` and restored true ranking (`R2` `0.5566` vs `CS32` `0.5287`).
2. **Context-Window Truncation (`512` -> `1024/2048`)**: Tokenising `s1_balanced` showed `77.3%` of Rust snippets exceeded `512` tokens (`24.3%` > `1,024`; `0.0%` > `2,048`; max `1,567`). Training `R2-v3` on `data-v3` (`18,272` triples) at `--max-len 1024` and evaluating at `--max-len 2048` jumped Rust S1 pooled AUC from `0.6656` to **`0.9594`** (`+0.2939`, `95% CI [+0.2516, +0.3400]`, 248 `problem_id` groups, 4,000 bootstrap draws).
3. **Leakage, Negative Masking & Licence Hygiene**:
   - **Zero group leakage**: Training splits filter out any snippet hash AND any `problem_id` / crate source file present in eval slices (`eval_hash_collisions = 0`, `eval_group_collisions = 0`), verified on both raw and normalised text.
   - **Scoped InfoNCE masking**: Masking same-group negatives across all rows hurt `s2_rust_mutants` (`0.7617 -> 0.4296`) because single-site mutants share the same source file. Restricting group masking strictly to `codeforces:` rows preserved mutant negatives.
   - **Licence gate**: Every shipped base, teacher, and corpus must be MIT or Apache-2.0. `jinaai/jina-code-embeddings-0.5b` (`cc-by-nc-4.0`) was excluded despite `0.9612` zero-shot F1.

---

## 4. Depth Pruning, Self-Distillation & Near-Miss Reality

### 4.1 Layer Depth & Block-Influence Pruning

- **Zero-shot pruning always collapses**: Dropping layers without recovery drops `owl-6l` to `0.6755` (all-negative baseline), `2g` (`-2L`) to `0.7177`, and BI-selected 6L Rust (`[0, 1, 6, 7, 8, 9]`) to `0.4239` AUC.
- **6 layers + fine-tune / rank self-KD is the Pareto knee**:
  - Python: `python-6l` matches 8L/10L F1 (`0.9600` P2) while cutting latency `33%` and disk `16%`. Dropping to 4L loses `8.3` F1 (`0.8767`).
  - Rust: Block-Influence pruning (`[0, 1, 6, 7, 8, 9]`) plus 1,200-step rank self-distillation from `rust-10l` (`KD-6L-BI`) achieves `0.9405` AUC vs `rust-10l` `0.9421` (`delta = -0.0016`, `95% CI [-0.0294, +0.0265]`).
  - 4L (`A1`: `0.9056` AUC) and Minitron width-pruning (`A2` 256H: `0.9015` S1, `0.4996` S2) cross the quality cliff.
- **Non-uniform `layer_types`**: Pruned checkpoints keep uneven global/sliding layers (`[full, sliding, full, sliding, sliding, full]`), so `EncoderConfig::is_global_layer` (`src/config.rs`) reads `layer_types` before falling back to `global_attn_every_n_layers`.

### 4.2 The Near-Miss / 1-Token Mutant Boundary

Pooled bi-encoder vectors compress away single-operator or single-literal differences (`+` vs `-`, `>` vs `>=`): near-miss F1 plateaus around `0.71` (`owl-int4`) and `s2_rust_mutants` AUC at `0.6573` (`rust-6l`).

- **Cross-encoders do not solve it cheaply**: A 17M cross-encoder saturated on Java BigCloneBench (`threshold = 0.01`, F1 `0.6755`) and required reranking `53%–97%` of gray-zone pairs.
- **AST-normalised dual-KD (`A4`)**: Training with normalised code + dual KD lifts `s2_rust_mutants` AUC from `0.6581` to `0.9313` (`+0.0917` over raw-text ablation `A5`), at a `-0.0046` S1 AUC trade-off (`0.9359` vs `0.9405`).
- **Production architecture**: `eg-judge` handles semantic similarity (`s1` / `s4_control`) and deterministic `syntax_factor` boilerplate suppression (`src/bi_encoder.rs`), while `engram`'s deterministic typed operator/literal veto (`0.9784` mutant reject at `< 1 ms`) and code graph resolve the near-miss band.

---

## 5. Runtime, Memory & Quantisation Optimisations

### 5.1 Latency Progression (Rust `s1_balanced`, `max_len=2048`, Apple M3 Metal)

| Stage | Change | p50 Metal | p95 Metal | Speedup vs Baseline |
| :--- | :--- | ---: | ---: | ---: |
| Baseline (`192277d`, 10L) | Dense `(seq, seq)` band mask, per-layer RoPE | `158.8 ms` | `269.1 ms` | `1.00×` |
| Wave 1 (`b0798ad`, 10L) | Per-block `ChunkedSwa` (`O(seq * radius)`) + RoPE cache | `130.4 ms` | `182.4 ms` | `1.22×` p50 / `1.48×` p95 |
| Depth + KD (`KD-6L-BI`, 6L) | 10L -> 6L BI `[0,1,6,7,8,9]` | `84.7 ms` | `121.3 ms` | `1.87×` |
| **Wave 2 Runtime (`d3aa52b`, 6L)** | **Batched `ChunkedSwa` (`BLOCK=128`) + fused `rope` + split GeGLU + `FusedNorm`** | **`40.5 ms`** | **`62.3 ms`** | **`3.92×`** |
| **Shipped INT8 (`v1.1.3+`, 6L)** | **Per-row INT8 + lazy on-device `TokEmbeddings::Int8`** | **`41.4 ms`** | **`59.4 ms`** | **`3.84×`** |

### 5.2 Quantisation & Memory Footprint

- **Per-row INT8 + lazy `TokEmbeddings::Int8` (Shipped)**: Embedding table (`38.68 MB` in F16, `60.3%` of checkpoint) stays `U8` + F16 row scales on device (`src/model/mod.rs`); only `<= 2048` looked-up rows dequantise per forward pass. Result: `-47%` disk (`55.87 -> 29.28 MB` Rust; `57.32 -> 30.74 MB` Python), `-25%` Peak RSS (`167.0 -> 124.6 MB` Rust; `170.3 -> 125.8 MB` Python), and `+0.0009` / `+0.0001` AUC delta (zero quality loss).
- **INT4 group-64 (Rejected)**: Shrinks disk to `17.26 MB` but loses `0.040` Rust AUC (`0.9405 -> 0.9001`) and spikes Peak RSS to `291.5 MB` (`+75%`) due to eager full-matrix dequantisation at load.
- **GGUF (`Q4_0`/`Q4_K`/`Q8_0`)**: Cut `owl` RSS (`803 -> 182 MB`) but added zero latency gain (`133–180 ms`) and dropped `owl` S1 F1 (`0.716 -> 0.622–0.711`).

### 5.3 Measured Constraint-Breaking Ceilings

| Lever | Measured Result | Decision |
| :--- | :--- | :--- |
| **MLX / PyTorch MPS** | `25.8 ms` (`1.54×`) / `31.0 ms` (`1.28×`) on F16 `KD-6L-BI` | Deferred: requires leaving pure-Rust `candle` single-binary contract |
| **Vocab replacement (`8k`/`16k` BPE)** | Drops Python F1 `-8.9` to `-16.4` points (`67%` rows uninitialized) | Rejected: requires full pre-training |
| **Sparse vocab table + id->row map** | `29.8 MB` disk, byte-exact | Superseded: lazy INT8 achieves `29.3 MB` disk and `124.6 MB` RSS without custom tokenizer remapping |
| **Static token embeddings (`blink`)** | Max `0.8009` Python S1 F1; `0.16–0.31` Rust S4 AUC | Closed: order-blind `a+b == b+a` fails near-miss |

---

## 6. Engineering Gotchas & Retractions Archive

<details>
<summary>Expand historical engineering gotchas &amp; retractions (5 items)</summary>

1. **`ettin-encoder-32m` `model.` prefix trap**: `pytorch_model.bin` nests weights under `model.*` (`62/66` tensors). Loading with `strict=False` silently leaves the encoder randomly initialised (`S1 AUC 0.51`, `S4-ctrl 0.97` from random-projection collisions). Always strip `model.` and assert zero missing `embeddings.*`/`layers.*`/`final_norm.*` keys.
2. **Baked-in `tokenizer.json` truncation cap**: HF `tokenizer.json` can carry `"truncation": {"max_length": 1024}` (or `256` on `python-6l`). Rust `tokenizers::Tokenizer::encode()` honours the file's truncation even when `--max-len 2048` is passed, which silently depressed Rust test AUC (`0.9420 -> 0.8828`) until stripped at export.
3. **`--stdin` chunk-local indexing**: `eg-judge --stdin` numbers `"index"` from `0` per process invocation. Batch harnesses splitting payloads at the `1 MiB` stdin cap must map `verdict["index"]` against the chunk slice, never the global list.
4. **Static embedding benchmark flaws (closed)**: Early `blink` scripts logged ms/text as ms/pair (`0.029 ms`), measured Python `RUSAGE_SELF` (`275.5 MB`) against Rust binary RSS, and built non-directional bigrams.
5. **Retracted Wave 1 latency impossibility claim**: Wave 1 initially concluded `p50 <= 45 ms` was impossible on Apple M3 for 6L Rust (`84.7 ms`). That claim was formally retracted in Wave 2 after batched `ChunkedSwa`, fused RoPE, and split GeGLU reached `40.5 ms` (`41.4 ms` INT8).

</details>

---

## 7. Playbook for Adding Language #N (TS/JS, Go, Java)

1. **Data factory**: Build clean `(anchor, positive, negative)` triples (MIT/Apache-2.0 sources only), enforcing zero snippet-hash and zero group-level (`problem_id`/file) overlap with eval splits on both raw and normalised code.
2. **Frozen balanced eval suite**: Construct `s1_balanced` (match length distributions so length-only AUC ≈ `0.50`), `s2_mutants`, and `s4_control`.
3. **Token-length audit**: Measure p50/p90/max BPE token length; set training `--max-len` to cover >= 75% and serving `max_len` in `index.json` to cover >= 99% (`512` for Python, `2048` for Rust).
4. **Teacher + BI-6L distillation**: Fine-tune 10L MIT init (`ettin-encoder-32m`), compute Block Influence to select 6 layers, and run 1,200-step rank self-distillation.
5. **Export & INT8 quantise**: Strip `"truncation"` from `tokenizer.json` and verify PyTorch-vs-Rust F16 parity (`max |delta| <= 2e-3`). Then check the INT8 round-trip in F16 (`.venv/bin/python scripts/quantize.py --model <ckpt> --verify`, read-only: it prints per-tensor `max |delta|`, per-row relative error, and per-row cosine, and exits non-zero below the `0.99` cosine / `0.05` per-row relative floors), and write the variant with `.venv/bin/python scripts/quantize.py --model <ckpt> --formats int8`.
6. **Calibrate threshold**: Fit threshold on dev split under `P1` (`cosine * syntax_factor`), record in `recipe.json` and `index.json`.
7. **Publish & document**: Add `docs/models/<lang>-6l.md`, publish via `scripts/publish_model.sh`, and run all 6 gates in `AGENTS.md` §4.
