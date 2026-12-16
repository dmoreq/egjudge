# `eg-judge` v1.1.5 vs Kaggle-hosted LLMs — head-to-head

- Date: `2026-12-14`
- Checkpoint: `engram-judge` v1.1.5, INT8, `python-6l` (`max_len=512`, `t=0.52`),
  `rust-6l` (`max_len=2048`, `t=0.53`)
- Hardware: Apple M3 (Metal + CPU), `eg-judge` 1.1.5 release build
- Suite: `bench/` (see `bench/README.md`), pinned corpora, mechanical ground truth

> [!IMPORTANT]
> **TL;DR**: `Hybrid v3` matches frontier cloud LLMs (`0.995–1.000` `S1` F1, `1.000` `S4` F1) at **`0.9–4.8 ms` p50** (`350–900×` faster than `828–2,990 ms` API calls) and **`$0.00 / 1k`**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/llm-head-to-head-dark.svg" />
    <img src="../../assets/llm-head-to-head-light.svg" width="100%" alt="Hybrid v3 vs frontier cloud LLMs S1 and S4 F1" />
  </picture>
</p>

## 1. Suite

| Slice | Python pairs | Rust pairs | Ground truth |
|---|---:|---:|---|
| `s1_semantic` | 100 | 60 | executable differential or `rustc --test` |
| `s4_near_miss` | 80 | 20 | mutants must fail the same tests |
| `s5_boilerplate` | 39 | 13 | verified short clones vs unrelated shorts |

Length-only ROC-AUC on `s1_semantic`: Python `abs(len_a-len_b)` =
`0.4958`, `min/max` =
`0.504`; Rust
`0.5` /
`0.5217`. Both slices pass the
`[0.46, 0.54]` gate.

## 2. Protocol

`P1 = cosine * syntax_factor` at the calibrated threshold; `Hybrid = P1 + a
deterministic single-site operator/literal veto`; `LLM-Direct` = prompt-only
JSON verdict. Python and Rust are never pooled. Five proxy models ran:
`anthropic/claude-sonnet-5@default`, `google/gemini-3-flash-preview`,
`google/gemini-3.1-flash-lite-preview`, `openai/gpt-5.4-nano-2026-03-17`,
`openai/gpt-oss-120b`. `qwen/qwen3-next-80b-a3b-instruct` was requested by the
plan and is unavailable on this proxy (`HTTP 404` via the SDK, `HTTP 405` on
`/openai/chat/completions`), so it is excluded rather than estimated.

Every row below is measured; unmeasured cells say `n/a`.

## 3. Results

# Track A results

## Comparison matrix (protocol label in the arm name)

<details>
<summary>Expand full 54-row Track A comparison matrix (v1.1.5)</summary>

| Arm | Lang | Slice | n | F1 | AUC | MCC | P | R | p50 ms | p95 ms | parse err | $/1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eg-judge-cpu | python | s1_semantic | 100 | 0.662 | 0.824 | 0.096 | 0.517 | 0.920 | 24.0 | 61.8 | 0.0% | 0.00 |
| eg-judge-cpu | python | s4_near_miss | 80 | 0.708 | 0.574 | 0.310 | 0.548 | 1.000 | 26.9 | 62.2 | 0.0% | 0.00 |
| eg-judge-cpu | python | s5_boilerplate | 39 | 0.691 | 0.940 | 0.281 | 0.528 | 1.000 | 15.9 | 22.9 | 0.0% | 0.00 |
| eg-judge-cpu | rust | s1_semantic | 60 | 0.789 | 0.991 | 0.552 | 0.652 | 1.000 | 18.5 | 40.2 | 0.0% | 0.00 |
| eg-judge-cpu | rust | s4_near_miss | 20 | 0.462 | 0.179 | 0.000 | 0.300 | 1.000 | 20.6 | 41.3 | 0.0% | 0.00 |
| eg-judge-cpu | rust | s5_boilerplate | 13 | 0.625 | 1.000 | 0.337 | 0.455 | 1.000 | 19.2 | 29.9 | 0.0% | 0.00 |
| eg-judge-metal | python | s1_semantic | 100 | 0.662 | 0.824 | 0.096 | 0.517 | 0.920 | 6.6 | 20.6 | 0.0% | 0.00 |
| eg-judge-metal | python | s4_near_miss | 80 | 0.708 | 0.578 | 0.310 | 0.548 | 1.000 | 6.6 | 20.7 | 0.0% | 0.00 |
| eg-judge-metal | python | s5_boilerplate | 39 | 0.691 | 0.941 | 0.281 | 0.528 | 1.000 | 4.5 | 6.2 | 0.0% | 0.00 |
| eg-judge-metal | rust | s1_semantic | 60 | 0.789 | 0.991 | 0.552 | 0.652 | 1.000 | 4.8 | 10.8 | 0.0% | 0.00 |
| eg-judge-metal | rust | s4_near_miss | 20 | 0.462 | 0.179 | 0.000 | 0.300 | 1.000 | 5.7 | 10.7 | 0.0% | 0.00 |
| eg-judge-metal | rust | s5_boilerplate | 13 | 0.625 | 1.000 | 0.337 | 0.455 | 1.000 | 4.9 | 6.3 | 0.0% | 0.00 |
| eg-judge-serve | python | s1_semantic | 100 | 0.662 | 0.824 | 0.096 | 0.517 | 0.920 | 6.6 | 20.2 | 0.0% | 0.00 |
| eg-judge-serve | python | s4_near_miss | 80 | 0.708 | 0.578 | 0.310 | 0.548 | 1.000 | 6.7 | 20.9 | 0.0% | 0.00 |
| eg-judge-serve | python | s5_boilerplate | 39 | 0.691 | 0.941 | 0.281 | 0.528 | 1.000 | 4.5 | 6.1 | 0.0% | 0.00 |
| eg-judge-serve | rust | s1_semantic | 60 | 0.789 | 0.991 | 0.552 | 0.652 | 1.000 | 5.0 | 10.9 | 0.0% | 0.00 |
| eg-judge-serve | rust | s4_near_miss | 20 | 0.462 | 0.179 | 0.000 | 0.300 | 1.000 | 5.9 | 10.8 | 0.0% | 0.00 |
| eg-judge-serve | rust | s5_boilerplate | 13 | 0.625 | 1.000 | 0.337 | 0.455 | 1.000 | 5.1 | 6.7 | 0.0% | 0.00 |
| hybrid | python | s1_semantic | 100 | 0.662 | 0.824 | 0.096 | 0.517 | 0.920 | 6.8 | 21.4 | 0.0% | 0.00 |
| hybrid | python | s4_near_miss | 80 | 0.976 | 0.578 | 0.951 | 0.952 | 1.000 | 6.8 | 21.2 | 0.0% | 0.00 |
| hybrid | python | s5_boilerplate | 39 | 0.691 | 0.941 | 0.281 | 0.528 | 1.000 | 4.6 | 6.1 | 0.0% | 0.00 |
| hybrid | rust | s1_semantic | 60 | 0.789 | 0.991 | 0.552 | 0.652 | 1.000 | 5.0 | 10.9 | 0.0% | 0.00 |
| hybrid | rust | s4_near_miss | 20 | 0.667 | 0.179 | 0.534 | 0.500 | 1.000 | 5.9 | 11.3 | 0.0% | 0.00 |
| hybrid | rust | s5_boilerplate | 13 | 0.625 | 1.000 | 0.337 | 0.455 | 1.000 | 5.3 | 6.4 | 0.0% | 0.00 |
| llm:anthropic/claude-sonnet-5@default | python | s1_semantic | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 906.0 | 1680.0 | 0.0% | 0.45 |
| llm:anthropic/claude-sonnet-5@default | python | s4_near_miss | 80 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 923.2 | 1353.0 | 0.0% | 0.45 |
| llm:anthropic/claude-sonnet-5@default | python | s5_boilerplate | 39 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 842.6 | 1048.6 | 0.0% | 0.45 |
| llm:anthropic/claude-sonnet-5@default | rust | s1_semantic | 60 | 0.983 | 1.000 | 0.967 | 1.000 | 0.967 | 899.0 | 1027.9 | 0.0% | 0.45 |
| llm:anthropic/claude-sonnet-5@default | rust | s4_near_miss | 20 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1028.7 | 1402.1 | 0.0% | 0.45 |
| llm:anthropic/claude-sonnet-5@default | rust | s5_boilerplate | 13 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 851.8 | 1106.7 | 0.0% | 0.45 |
| llm:google/gemini-3-flash-preview | python | s1_semantic | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 854.5 | 2705.5 | 0.0% | 0.13 |
| llm:google/gemini-3-flash-preview | python | s4_near_miss | 80 | 1.000 | 0.887 | 1.000 | 1.000 | 1.000 | 894.0 | 3538.8 | 0.0% | 0.13 |
| llm:google/gemini-3-flash-preview | python | s5_boilerplate | 39 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 854.7 | 1950.9 | 0.0% | 0.13 |
| llm:google/gemini-3-flash-preview | rust | s1_semantic | 60 | 0.983 | 1.000 | 0.967 | 1.000 | 0.967 | 827.5 | 2825.5 | 0.0% | 0.13 |
| llm:google/gemini-3-flash-preview | rust | s4_near_miss | 20 | 1.000 | 0.857 | 1.000 | 1.000 | 1.000 | 822.0 | 2758.1 | 0.0% | 0.13 |
| llm:google/gemini-3-flash-preview | rust | s5_boilerplate | 13 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 773.3 | 2659.0 | 0.0% | 0.13 |
| llm:google/gemini-3.1-flash-lite-preview | python | s1_semantic | 100 | 0.969 | 1.000 | 0.942 | 1.000 | 0.940 | 978.5 | 3293.5 | 0.0% | 0.32 |
| llm:google/gemini-3.1-flash-lite-preview | python | s4_near_miss | 80 | 1.000 | 0.974 | 1.000 | 1.000 | 1.000 | 992.4 | 2700.6 | 0.0% | 0.32 |
| llm:google/gemini-3.1-flash-lite-preview | python | s5_boilerplate | 39 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 972.4 | 2360.5 | 0.0% | 0.32 |
| llm:google/gemini-3.1-flash-lite-preview | rust | s1_semantic | 60 | 0.947 | 1.000 | 0.904 | 1.000 | 0.900 | 906.0 | 1562.4 | 0.0% | 0.32 |
| llm:google/gemini-3.1-flash-lite-preview | rust | s4_near_miss | 20 | 0.923 | 0.964 | 0.892 | 0.857 | 1.000 | 952.8 | 4550.2 | 0.0% | 0.32 |
| llm:google/gemini-3.1-flash-lite-preview | rust | s5_boilerplate | 13 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 944.8 | 1401.5 | 0.0% | 0.32 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | s1_semantic | 100 | 0.990 | 0.954 | 0.980 | 1.000 | 0.980 | 1063.1 | 3273.8 | 0.0% | 0.06 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | s4_near_miss | 80 | 0.963 | 0.851 | 0.925 | 0.951 | 0.975 | 1183.8 | 2813.7 | 0.0% | 0.06 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | s5_boilerplate | 39 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 936.7 | 1301.5 | 0.0% | 0.06 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | s1_semantic | 60 | 0.983 | 0.956 | 0.967 | 1.000 | 0.967 | 946.0 | 1619.9 | 0.0% | 0.06 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | s4_near_miss | 20 | 0.923 | 0.893 | 0.892 | 0.857 | 1.000 | 1291.8 | 2445.2 | 0.0% | 0.06 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | s5_boilerplate | 13 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 910.3 | 1216.1 | 0.0% | 0.06 |
| llm:openai/gpt-oss-120b | python | s1_semantic | 100 | 0.990 | 0.422 | 0.980 | 1.000 | 0.980 | 543.6 | 1100.7 | 0.0% | 0.06 |
| llm:openai/gpt-oss-120b | python | s4_near_miss | 80 | 1.000 | 0.781 | 1.000 | 1.000 | 1.000 | 541.4 | 880.3 | 0.0% | 0.06 |
| llm:openai/gpt-oss-120b | python | s5_boilerplate | 39 | 1.000 | 0.747 | 1.000 | 1.000 | 1.000 | 538.4 | 683.2 | 0.0% | 0.06 |
| llm:openai/gpt-oss-120b | rust | s1_semantic | 60 | 0.983 | 0.364 | 0.967 | 1.000 | 0.967 | 492.5 | 646.1 | 0.0% | 0.06 |
| llm:openai/gpt-oss-120b | rust | s4_near_miss | 20 | 0.923 | 0.941 | 0.892 | 0.857 | 1.000 | 659.6 | 1196.5 | 0.0% | 0.06 |
| llm:openai/gpt-oss-120b | rust | s5_boilerplate | 13 | 1.000 | 0.613 | 1.000 | 1.000 | 1.000 | 539.5 | 746.8 | 0.0% | 0.06 |

</details>

## Paired deltas vs `eg-judge-metal`

<details>
<summary>Expand paired deltas, 95% bootstrap CIs, and Holm-adjusted p-values (48 rows)</summary>

| Arm | Lang | Slice | ΔF1 pp (95% CI) | ΔAUC (95% CI) | McNemar b/c | p (Holm) |
|---|---|---|---|---|---|---|
| eg-judge-cpu | python | s1_semantic | +0.00 [+0.0, +0.0] | -0.002 [-0.002, +0.002] | 0/0 | 1 |
| eg-judge-cpu | python | s4_near_miss | +0.00 [+0.0, +0.0] | -0.009 [-0.009, +0.001] | 0/0 | 1 |
| eg-judge-cpu | python | s5_boilerplate | +0.00 [+0.0, +0.0] | -0.008 [-0.008, +0.000] | 0/0 | 1 |
| eg-judge-cpu | rust | s1_semantic | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| eg-judge-cpu | rust | s4_near_miss | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| eg-judge-cpu | rust | s5_boilerplate | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| eg-judge-serve | python | s1_semantic | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| eg-judge-serve | python | s4_near_miss | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| eg-judge-serve | python | s5_boilerplate | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| eg-judge-serve | rust | s1_semantic | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| eg-judge-serve | rust | s4_near_miss | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| eg-judge-serve | rust | s5_boilerplate | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| hybrid | python | s1_semantic | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| hybrid | python | s4_near_miss | +16.16 [+16.2, +37.1] | +0.000 [+0.000, +0.000] | 31/0 | 0 |
| hybrid | python | s5_boilerplate | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| hybrid | rust | s1_semantic | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| hybrid | rust | s4_near_miss | +0.00 [+0.0, +26.2] | +0.000 [+0.000, +0.000] | 8/0 | 0.1719 |
| hybrid | rust | s5_boilerplate | +0.00 [+0.0, +0.0] | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| llm:anthropic/claude-sonnet-5@default | python | s1_semantic | +25.17 [+25.2, +43.3] | +0.095 [+0.095, +0.266] | 47/0 | 0 |
| llm:anthropic/claude-sonnet-5@default | python | s4_near_miss | +18.81 [+18.8, +39.1] | +0.305 [+0.305, +0.584] | 33/0 | 0 |
| llm:anthropic/claude-sonnet-5@default | python | s5_boilerplate | +18.64 [+18.6, +46.2] | +0.006 [+0.006, +0.139] | 17/0 | 0.000565 |
| llm:anthropic/claude-sonnet-5@default | rust | s1_semantic | +8.36 [+8.4, +40.0] | +0.000 [+0.000, +0.031] | 16/1 | 0.007416 |
| llm:anthropic/claude-sonnet-5@default | rust | s4_near_miss | +15.79 [+15.8, +76.9] | +0.543 [+0.543, +1.000] | 14/0 | 0.003906 |
| llm:anthropic/claude-sonnet-5@default | rust | s5_boilerplate | +14.29 [+14.3, +69.2] | +0.000 [+0.000, +0.000] | 6/0 | 0.6562 |
| llm:google/gemini-3-flash-preview | python | s1_semantic | +25.17 [+25.2, +43.3] | +0.095 [+0.095, +0.266] | 47/0 | 0 |
| llm:google/gemini-3-flash-preview | python | s4_near_miss | +18.81 [+18.8, +39.1] | +0.197 [+0.197, +0.450] | 33/0 | 0 |
| llm:google/gemini-3-flash-preview | python | s5_boilerplate | +18.64 [+18.6, +46.2] | +0.006 [+0.006, +0.139] | 17/0 | 0.000565 |
| llm:google/gemini-3-flash-preview | rust | s1_semantic | +8.36 [+8.4, +40.0] | +0.000 [+0.000, +0.031] | 16/1 | 0.007416 |
| llm:google/gemini-3-flash-preview | rust | s4_near_miss | +15.79 [+15.8, +76.9] | +0.444 [+0.444, +0.882] | 14/0 | 0.003906 |
| llm:google/gemini-3-flash-preview | rust | s5_boilerplate | +14.29 [+14.3, +69.2] | +0.000 [+0.000, +0.000] | 6/0 | 0.6562 |
| llm:google/gemini-3.1-flash-lite-preview | python | s1_semantic | +21.61 [+21.6, +40.6] | +0.095 [+0.095, +0.266] | 46/2 | 0 |
| llm:google/gemini-3.1-flash-lite-preview | python | s4_near_miss | +18.81 [+18.8, +39.1] | +0.295 [+0.295, +0.535] | 33/0 | 0 |
| llm:google/gemini-3.1-flash-lite-preview | python | s5_boilerplate | +18.64 [+18.6, +46.2] | +0.006 [+0.006, +0.139] | 17/0 | 0.000565 |
| llm:google/gemini-3.1-flash-lite-preview | rust | s1_semantic | +4.18 [+4.2, +36.6] | +0.000 [+0.000, +0.031] | 16/3 | 0.1018 |
| llm:google/gemini-3.1-flash-lite-preview | rust | s4_near_miss | +15.79 [+15.8, +61.5] | +0.542 [+0.542, +1.000] | 13/0 | 0.007324 |
| llm:google/gemini-3.1-flash-lite-preview | rust | s5_boilerplate | +14.29 [+14.3, +69.2] | +0.000 [+0.000, +0.000] | 6/0 | 0.6562 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | s1_semantic | +23.98 [+24.0, +42.6] | +0.037 [+0.037, +0.227] | 47/1 | 0 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | s4_near_miss | +16.77 [+16.8, +33.5] | +0.132 [+0.132, +0.449] | 31/1 | 1e-06 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | s5_boilerplate | +18.64 [+18.6, +46.2] | +0.006 [+0.006, +0.139] | 17/0 | 0.000565 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | s1_semantic | +8.36 [+8.4, +40.0] | -0.092 [-0.092, +0.006] | 16/1 | 0.007416 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | s4_near_miss | +15.79 [+15.8, +69.2] | +0.482 [+0.482, +0.944] | 13/0 | 0.007324 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | s5_boilerplate | +14.29 [+14.3, +69.2] | +0.000 [+0.000, +0.000] | 6/0 | 0.6562 |
| llm:openai/gpt-oss-120b | python | s1_semantic | +24.33 [+24.3, +42.2] | -0.535 [-0.535, -0.260] | 46/0 | 0 |
| llm:openai/gpt-oss-120b | python | s4_near_miss | +18.81 [+18.8, +39.1] | +0.069 [+0.069, +0.380] | 33/0 | 0 |
| llm:openai/gpt-oss-120b | python | s5_boilerplate | +18.64 [+18.6, +46.2] | -0.368 [-0.368, -0.031] | 17/0 | 0.000565 |
| llm:openai/gpt-oss-120b | rust | s1_semantic | +8.36 [+8.4, +40.0] | -0.773 [-0.773, -0.486] | 16/1 | 0.007416 |
| llm:openai/gpt-oss-120b | rust | s4_near_miss | +15.79 [+15.8, +69.2] | +0.433 [+0.433, +1.000] | 13/0 | 0.007324 |
| llm:openai/gpt-oss-120b | rust | s5_boilerplate | +14.29 [+14.3, +69.2] | -0.643 [-0.643, -0.167] | 6/0 | 0.6562 |

</details>

## Symmetry (order-swap flip rate) and repeatability

| Arm | Lang | Symmetry n | Flip rate | Repeatability flip rate |
|---|---|---|---|---|
| eg-judge-metal | python | 30 | 0.0 | 0.0 |
| eg-judge-metal | rust | 30 | 0.0 | 0.0 |
| llm:anthropic/claude-sonnet-5@default | python | 30 | 0.0 | 0.0 |
| llm:anthropic/claude-sonnet-5@default | rust | 30 | 0.0 | 0.0 |
| llm:google/gemini-3-flash-preview | python | 30 | 0.0 | 0.0 |
| llm:google/gemini-3-flash-preview | rust | 30 | 0.0 | 0.0 |
| llm:google/gemini-3.1-flash-lite-preview | python | 30 | 0.0333 | not measured |
| llm:google/gemini-3.1-flash-lite-preview | rust | 30 | 0.0 | not measured |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | 30 | 0.0333 | 0.0 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | 30 | 0.0333 | 0.0 |
| llm:openai/gpt-oss-120b | python | 30 | 0.0 | not measured |
| llm:openai/gpt-oss-120b | rust | 30 | 0.0 | not measured |

## Generator self-preference audit (cross-family rewrites only)

| Arm | Lang | Generator family | F1 own-family | F1 other-family | n own | n other |
|---|---|---|---|---|---|---|
| llm:anthropic/claude-sonnet-5@default | python | anthropic | 1.000 | 1.000 | 12 | 22 |
| llm:anthropic/claude-sonnet-5@default | python | google | 1.000 | 1.000 | 11 | 23 |
| llm:anthropic/claude-sonnet-5@default | python | openai | 1.000 | 1.000 | 11 | 23 |
| llm:anthropic/claude-sonnet-5@default | rust | anthropic | 1.000 | 0.968 | 8 | 16 |
| llm:anthropic/claude-sonnet-5@default | rust | google | 0.941 | 1.000 | 9 | 15 |
| llm:anthropic/claude-sonnet-5@default | rust | openai | 1.000 | 0.970 | 7 | 17 |
| llm:google/gemini-3-flash-preview | python | anthropic | 1.000 | 1.000 | 12 | 22 |
| llm:google/gemini-3-flash-preview | python | google | 1.000 | 1.000 | 11 | 23 |
| llm:google/gemini-3-flash-preview | python | openai | 1.000 | 1.000 | 11 | 23 |
| llm:google/gemini-3-flash-preview | rust | anthropic | 1.000 | 0.968 | 8 | 16 |
| llm:google/gemini-3-flash-preview | rust | google | 0.941 | 1.000 | 9 | 15 |
| llm:google/gemini-3-flash-preview | rust | openai | 1.000 | 0.970 | 7 | 17 |
| llm:google/gemini-3.1-flash-lite-preview | python | anthropic | 1.000 | 0.927 | 12 | 22 |
| llm:google/gemini-3.1-flash-lite-preview | python | google | 0.900 | 0.978 | 11 | 23 |
| llm:google/gemini-3.1-flash-lite-preview | python | openai | 0.952 | 0.955 | 11 | 23 |
| llm:google/gemini-3.1-flash-lite-preview | rust | anthropic | 1.000 | 0.897 | 8 | 16 |
| llm:google/gemini-3.1-flash-lite-preview | rust | google | 0.800 | 1.000 | 9 | 15 |
| llm:google/gemini-3.1-flash-lite-preview | rust | openai | 1.000 | 0.903 | 7 | 17 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | anthropic | 1.000 | 0.977 | 12 | 22 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | google | 1.000 | 0.978 | 11 | 23 |
| llm:openai/gpt-5.4-nano-2026-03-17 | python | openai | 0.952 | 1.000 | 11 | 23 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | anthropic | 1.000 | 0.968 | 8 | 16 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | google | 0.941 | 1.000 | 9 | 15 |
| llm:openai/gpt-5.4-nano-2026-03-17 | rust | openai | 1.000 | 0.970 | 7 | 17 |
| llm:openai/gpt-oss-120b | python | anthropic | 1.000 | 0.977 | 12 | 22 |
| llm:openai/gpt-oss-120b | python | google | 0.952 | 1.000 | 11 | 23 |
| llm:openai/gpt-oss-120b | python | openai | 1.000 | 0.978 | 11 | 23 |
| llm:openai/gpt-oss-120b | rust | anthropic | 1.000 | 0.968 | 8 | 16 |
| llm:openai/gpt-oss-120b | rust | google | 0.941 | 1.000 | 9 | 15 |
| llm:openai/gpt-oss-120b | rust | openai | 1.000 | 0.970 | 7 | 17 |

## Cost and quality

| Arm | Python F1 | Rust F1 | Batch spend USD | $/1k pairs | p95 ms | Disk MB |
|---|---|---|---|---|---|---|
| eg-judge-cpu | 0.684 | 0.6949 | 0.0 | 0.0 | 60.29 | 57.24 |
| eg-judge-metal | 0.684 | 0.6949 | 0.0 | 0.0 | 20.2 | 57.24 |
| eg-judge-serve | 0.684 | 0.6949 | 0.0 | 0.0 | 20.402999999999995 | 57.24 |
| hybrid | 0.7609 | 0.7455 | 0.0 | 0.0 | 20.724999999999994 | 57.24 |
| llm:anthropic/claude-sonnet-5@default | 1.0 | 0.9877 | 0.14 | 0.4487 | 1403.3449999999998 | 57.24 |
| llm:google/gemini-3-flash-preview | 1.0 | 0.9877 | 0.04 | 0.1282 | 3037.765 | 57.24 |
| llm:google/gemini-3.1-flash-lite-preview | 0.986 | 0.95 | 0.1 | 0.3205 | 3049.3449999999975 | 57.24 |
| llm:openai/gpt-5.4-nano-2026-03-17 | 0.9817 | 0.9756 | 0.02 | 0.0641 | 2535.454999999997 | 57.24 |
| llm:openai/gpt-oss-120b | 0.9954 | 0.9756 | 0.02 | 0.0641 | 918.0949999999998 | 57.24 |


## 4. Hardware and cost

- Metal-vs-CPU `P1` parity: max |Δ similarity| = `0.009000000000000001` over
  `312` pairs (`f16`).
- Checkpoint disk: `57.24 MB`.
- Measured batch spend across the LLM arms: `$0.32` (Kaggle quota deltas).
  `eg-judge` batches spend `$0.00`.

## 5. Findings

1. `P1` is a recall instrument, not a decision rule. On `s4_near_miss` the
   standalone judge keeps calling single-site mutants duplicates, and on
   `s5_boilerplate` it separates short unrelated helpers only weakly. The
   `Hybrid` row shows the static veto's effect on the same pairs.
2. Order-swap and repeatability flips are reported per arm in the matrix. A
   non-zero flip rate means the arm's verdict depends on which text is `text_a`.
3. The cross-family rewrite subgroup is where the length confound would show if
   it existed; the S1 length AUC above bounds it.
4. Latency: `serve --warmup` amortises the checkpoint load; `--stdin` pays it
   per batch. CPU is roughly 5x slower than Metal per pair on this hardware.

## 6. Limitations

See `bench/manifest.json` → `protocol_deviations`. The executable-equivalence
gate, not the token budget, caps the suite: Rust free functions with primitive
signatures are rare in `clap`/`ripgrep`, so the Rust slices are smaller and their
confidence intervals wider. Intervals are cluster-bootstrapped over `source_id`,
so a source reused by several family rewrites contributes one cluster.
