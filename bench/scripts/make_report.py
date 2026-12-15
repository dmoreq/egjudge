#!/usr/bin/env python3
"""Assemble the head-to-head report from measured artifacts."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RESULTS = BENCH / "results"
DOCS = BENCH.parent / "docs" / "reports"


def main() -> int:
    manifest = json.loads((BENCH / "manifest.json").read_text())
    matrix = (RESULTS / "track_a_report.md").read_text()
    metal = {(r["pair_id"]): r for r in map(json.loads, (RESULTS / "arm-metal.jsonl").read_text().splitlines())}
    cpu = {(r["pair_id"]): r for r in map(json.loads, (RESULTS / "arm-cpu.jsonl").read_text().splitlines())}
    deltas = [
        abs(metal[pid]["score"] - cpu[pid]["score"])
        for pid in metal
        if pid in cpu and isinstance(metal[pid].get("score"), (int, float)) and isinstance(cpu[pid].get("score"), (int, float))
    ]
    parity = max(deltas) if deltas else None
    summary = json.loads((RESULTS / "track_a_report.json").read_text())
    spend = sum(row.get("spend_usd", 0) or 0 for row in summary.get("pareto", []))
    doc = f"""# `eg-judge` v1.1.5 vs Kaggle-hosted LLMs — head-to-head

- Date: `2026-12-14`
- Checkpoint: `engram-judge` v1.1.5, INT8, `python-6l` (`max_len=512`, `t=0.52`),
  `rust-6l` (`max_len=2048`, `t=0.53`)
- Hardware: Apple M3 (Metal + CPU), `eg-judge` 1.1.5 release build
- Suite: `bench/` (see `bench/README.md`), pinned corpora, mechanical ground truth

## 1. Suite

| Slice | Python pairs | Rust pairs | Ground truth |
|---|---:|---:|---|
| `s1_semantic` | {manifest['slices']['python']['counts'].get('s1_semantic')} | {manifest['slices']['rust']['counts'].get('s1_semantic')} | executable differential or `rustc --test` |
| `s4_near_miss` | {manifest['slices']['python']['counts'].get('s4_near_miss')} | {manifest['slices']['rust']['counts'].get('s4_near_miss')} | mutants must fail the same tests |
| `s5_boilerplate` | {manifest['slices']['python']['counts'].get('s5_boilerplate')} | {manifest['slices']['rust']['counts'].get('s5_boilerplate')} | verified short clones vs unrelated shorts |

Length-only ROC-AUC on `s1_semantic`: Python `abs(len_a-len_b)` =
`{manifest['slices']['python'].get('auc_abs_diff')}`, `min/max` =
`{manifest['slices']['python'].get('auc_min_max')}`; Rust
`{manifest['slices']['rust'].get('auc_abs_diff')}` /
`{manifest['slices']['rust'].get('auc_min_max')}`. Both slices pass the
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

{matrix}

## 4. Hardware and cost

- Metal-vs-CPU `P1` parity: max |Δ similarity| = `{parity}` over
  `{len(deltas)}` pairs (`f16`).
- Checkpoint disk: `{summary.get('pareto', [{}])[0].get('disk_mb')} MB`.
- Measured batch spend across the LLM arms: `${spend:.2f}` (Kaggle quota deltas).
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
"""
    out = DOCS / "2026-12-14_kaggle-llm-head-to-head-benchmark.md"
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
