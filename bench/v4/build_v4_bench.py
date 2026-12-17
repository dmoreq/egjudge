#!/usr/bin/env python3
"""Generate the Phase 2 v4 benchmark datasets under bench/v4/datasets/.

All pairs and retrieval corpora are self-contained, MIT/Apache-2.0 clean,
deterministic (PYTHONHASHSEED=0), and length-balanced on S1/long_context slices.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "datasets"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def _pad_to_match(text: str, target_len: int, comment_prefix: str) -> str:
    # Keep length-only AUC at 0.5000 without altering semantics.
    lines = text.splitlines()
    while len("\n".join(lines)) + 35 <= target_len:
        lines.insert(1, f"    {comment_prefix} invariant check step")
    cur = "\n".join(lines)
    rem = target_len - len(cur)
    if rem >= len(comment_prefix) + 2:
        lines.insert(1, f"{comment_prefix} " + ("_" * (rem - len(comment_prefix) - 2)))
    return "\n".join(lines)


def _js_templates() -> list[tuple[str, str, str, str]]:
    """Return (name, pos_a, pos_b, hard_neg) tuples for JS/MJS."""
    items = [
        (
            "sum_even",
            "export function sumEven(nums) {\n  let total = 0;\n  for (const n of nums) {\n    if (n % 2 === 0) total += n;\n  }\n  return total;\n}",
            "export const addEven = (arr) => arr.reduce((acc, v) => (v % 2 === 0 ? acc + v : acc), 0);",
            "export function countOdd(nums) {\n  let total = 0;\n  for (const n of nums) {\n    if (n % 2 !== 0) total += 1;\n  }\n  return total;\n}",
        ),
        (
            "clamp_val",
            "export function clampValue(x, lo, hi) {\n  if (x < lo) return lo;\n  if (x > hi) return hi;\n  return x;\n}",
            "export const boundNumber = (val, minV, maxV) => Math.min(maxV, Math.max(minV, val));",
            "export function wrapRange(x, lo, hi) {\n  const span = hi - lo;\n  if (span <= 0) return lo;\n  return lo + ((x - lo) % span);\n}",
        ),
        (
            "dedup_keys",
            "export function uniqueByKey(items, keyFn) {\n  const seen = new Set();\n  const out = [];\n  for (const item of items) {\n    const k = keyFn(item);\n    if (!seen.has(k)) {\n      seen.add(k);\n      out.push(item);\n    }\n  }\n  return out;\n}",
            "export const dedupeList = (rows, pick) => {\n  const map = new Map();\n  for (const row of rows) {\n    const id = pick(row);\n    if (!map.has(id)) map.set(id, row);\n  }\n  return Array.from(map.values());\n};",
            "export function groupByKey(items, keyFn) {\n  const groups = new Map();\n  for (const item of items) {\n    const k = keyFn(item);\n    const list = groups.get(k) ?? [];\n    list.push(item);\n    groups.set(k, list);\n  }\n  return groups;\n}",
        ),
        (
            "retry_async",
            "export async function retryOp(fn, attempts) {\n  let lastErr;\n  for (let i = 0; i < attempts; i += 1) {\n    try {\n      return await fn();\n    } catch (err) {\n      lastErr = err;\n    }\n  }\n  throw lastErr;\n}",
            "export async function withRetries(task, maxTries) {\n  let err = null;\n  let step = 0;\n  while (step < maxTries) {\n    try {\n      return await task();\n    } catch (e) {\n      err = e;\n      step += 1;\n    }\n  }\n  throw err;\n}",
            "export async function raceTimeout(fn, ms) {\n  let timer;\n  const timeout = new Promise((_, rej) => {\n    timer = setTimeout(() => rej(new Error('timeout')), ms);\n  });\n  try {\n    return await Promise.race([fn(), timeout]);\n  } finally {\n    clearTimeout(timer);\n  }\n}",
        ),
        (
            "chunk_array",
            "export function chunkList(arr, size) {\n  if (size <= 0) return [];\n  const out = [];\n  for (let i = 0; i < arr.length; i += size) {\n    out.push(arr.slice(i, i + size));\n  }\n  return out;\n}",
            "export const splitBatches = (items, width) => {\n  if (width <= 0) return [];\n  const batches = [];\n  let offset = 0;\n  while (offset < items.length) {\n    batches.push(items.slice(offset, offset + width));\n    offset += width;\n  }\n  return batches;\n};",
            "export function slidingWindows(arr, width) {\n  if (width <= 0 || width > arr.length) return [];\n  const out = [];\n  for (let i = 0; i <= arr.length - width; i += 1) {\n    out.push(arr.slice(i, i + width));\n  }\n  return out;\n}",
        ),
        (
            "pick_fields",
            "export function pickFields(obj, keys) {\n  const out = {};\n  for (const k of keys) {\n    if (Object.hasOwn(obj, k)) out[k] = obj[k];\n  }\n  return out;\n}",
            "export const selectProps = (src, fields) => fields.reduce((acc, f) => {\n  if (Object.hasOwn(src, f)) acc[f] = src[f];\n  return acc;\n}, {});",
            "export function omitFields(obj, keys) {\n  const skip = new Set(keys);\n  const out = {};\n  for (const [k, v] of Object.entries(obj)) {\n    if (!skip.has(k)) out[k] = v;\n  }\n  return out;\n}",
        ),
    ]
    return items


def _ts_templates() -> list[tuple[str, str, str, str]]:
    items = [
        (
            "ts_sum_even",
            "export function sumEven(nums: readonly number[]): number {\n  let total = 0;\n  for (const n of nums) {\n    if (n % 2 === 0) total += n;\n  }\n  return total;\n}",
            "export const addEven = (arr: readonly number[]): number =>\n  arr.reduce((acc: number, v: number) => (v % 2 === 0 ? acc + v : acc), 0);",
            "export function countOdd(nums: readonly number[]): number {\n  let total = 0;\n  for (const n of nums) {\n    if (n % 2 !== 0) total += 1;\n  }\n  return total;\n}",
        ),
        (
            "ts_clamp",
            "export function clampNumber(x: number, lo: number, hi: number): number {\n  if (x < lo) return lo;\n  if (x > hi) return hi;\n  return x;\n}",
            "export const boundScalar = (v: number, minV: number, maxV: number): number =>\n  Math.min(maxV, Math.max(minV, v));",
            "export function normalizeRatio(x: number, lo: number, hi: number): number {\n  if (hi <= lo) return 0;\n  return (x - lo) / (hi - lo);\n}",
        ),
        (
            "ts_dedup",
            "export function uniqueBy<T, K>(items: readonly T[], keyFn: (x: T) => K): T[] {\n  const seen = new Set<K>();\n  const out: T[] = [];\n  for (const item of items) {\n    const k = keyFn(item);\n    if (!seen.has(k)) {\n      seen.add(k);\n      out.push(item);\n    }\n  }\n  return out;\n}",
            "export function dedupeRecords<T, K>(rows: readonly T[], pick: (r: T) => K): T[] {\n  const index = new Map<K, T>();\n  for (const row of rows) {\n    const id = pick(row);\n    if (!index.has(id)) index.set(id, row);\n  }\n  return Array.from(index.values());\n}",
            "export function groupRecords<T, K>(items: readonly T[], keyFn: (x: T) => K): Map<K, T[]> {\n  const groups = new Map<K, T[]>();\n  for (const item of items) {\n    const k = keyFn(item);\n    const bucket = groups.get(k) ?? [];\n    bucket.push(item);\n    groups.set(k, bucket);\n  }\n  return groups;\n}",
        ),
        (
            "ts_partition",
            "export function partitionList<T>(items: readonly T[], pred: (v: T) => boolean): [T[], T[]] {\n  const yes: T[] = [];\n  const no: T[] = [];\n  for (const item of items) {\n    if (pred(item)) yes.push(item); else no.push(item);\n  }\n  return [yes, no];\n}",
            "export const splitByPredicate = <T>(rows: readonly T[], check: (x: T) => boolean): [T[], T[]] => {\n  const left: T[] = [];\n  const right: T[] = [];\n  rows.forEach((r) => (check(r) ? left : right).push(r));\n  return [left, right];\n};",
            "export function takeWhile<T>(items: readonly T[], pred: (v: T) => boolean): T[] {\n  const out: T[] = [];\n  for (const item of items) {\n    if (!pred(item)) break;\n    out.push(item);\n  }\n  return out;\n}",
        ),
        (
            "ts_chunk",
            "export function chunkSlice<T>(arr: readonly T[], size: number): T[][] {\n  if (size <= 0) return [];\n  const out: T[][] = [];\n  for (let i = 0; i < arr.length; i += size) {\n    out.push(arr.slice(i, i + size));\n  }\n  return out;\n}",
            "export const batchItems = <T>(items: readonly T[], width: number): T[][] => {\n  if (width <= 0) return [];\n  const batches: T[][] = [];\n  let pos = 0;\n  while (pos < items.length) {\n    batches.push(items.slice(pos, pos + width));\n    pos += width;\n  }\n  return batches;\n};",
            "export function windowSlice<T>(arr: readonly T[], width: number): T[][] {\n  if (width <= 0 || width > arr.length) return [];\n  const out: T[][] = [];\n  for (let i = 0; i <= arr.length - width; i += 1) {\n    out.push(arr.slice(i, i + width));\n  }\n  return out;\n}",
        ),
        (
            "ts_merge_sorted",
            "export function mergeSorted(a: readonly number[], b: readonly number[]): number[] {\n  const out: number[] = [];\n  let i = 0;\n  let j = 0;\n  while (i < a.length && j < b.length) {\n    if (a[i] <= b[j]) { out.push(a[i]); i += 1; } else { out.push(b[j]); j += 1; }\n  }\n  return out.concat(a.slice(i), b.slice(j));\n}",
            "export function combineOrdered(left: readonly number[], right: readonly number[]): number[] {\n  const merged: number[] = [];\n  let li = 0;\n  let ri = 0;\n  while (li < left.length || ri < right.length) {\n    if (ri >= right.length || (li < left.length && left[li] <= right[ri])) {\n      merged.push(left[li]);\n      li += 1;\n    } else {\n      merged.push(right[ri]);\n      ri += 1;\n    }\n  }\n  return merged;\n}",
            "export function intersectSorted(a: readonly number[], b: readonly number[]): number[] {\n  const out: number[] = [];\n  let i = 0;\n  let j = 0;\n  while (i < a.length && j < b.length) {\n    if (a[i] === b[j]) { out.push(a[i]); i += 1; j += 1; }\n    else if (a[i] < b[j]) i += 1;\n    else j += 1;\n  }\n  return out;\n}",
        ),
    ]
    return items


def _build_js_or_ts_suite(
    prefix: str, templates: list[tuple[str, str, str, str]], is_js: bool
) -> list[dict]:
    rng = random.Random(42 if is_js else 99)
    rows: list[dict] = []
    # 60 s1_semantic (30 pos, 30 neg)
    for idx in range(30):
        name, a, b, neg = templates[idx % len(templates)]
        variant = f"// variant {idx}\n"
        ta = variant + a.replace("total", f"total_{idx % 5}").replace("items", f"items_{idx % 4}")
        tb = variant + b.replace("acc", f"acc_{idx % 5}").replace("rows", f"rows_{idx % 4}")
        tn = variant + neg.replace("total", f"cnt_{idx % 5}").replace("items", f"elems_{idx % 4}")
        # Balance lengths across pos and neg pairs so length-only AUC stays in [0.46, 0.54]
        target = max(len(ta), len(tb), len(tn)) + 40
        ta = _pad_to_match(ta, target, "//")
        tb = _pad_to_match(tb, target, "//")
        tn = _pad_to_match(tn, target, "//")
        sub = "js_esm" if (is_js and idx % 2 == 0) else ("js_cjs" if is_js else "ts_typed")
        rows.append({
            "pair_id": f"{prefix}-s1-pos-{idx:03d}",
            "language": "typescript",
            "slice": "s1_semantic",
            "subgroup": sub,
            "label": 1,
            "source_id": f"{prefix}:{name}:{idx}",
            "text_a": ta,
            "text_b": tb,
        })
        rows.append({
            "pair_id": f"{prefix}-s1-neg-{idx:03d}",
            "language": "typescript",
            "slice": "s1_semantic",
            "subgroup": sub,
            "label": 0,
            "source_id": f"{prefix}:{name}:{idx}",
            "text_a": ta,
            "text_b": tn,
        })

    # 40 s4_near_miss (20 pos pure rename, 20 neg single-site mutant)
    mut_swaps = [("===", "!=="), ("<=", "<"), ("+=", "-="), ("&&", "||"), ("0", "1")]
    for idx in range(20):
        name, a, _, _ = templates[idx % len(templates)]
        tag = f"// nm {idx}\n"
        base = tag + a
        renamed = tag + a.replace("total", "sumAcc").replace("nums", "values").replace("items", "entries")
        op_a, op_b = mut_swaps[idx % len(mut_swaps)]
        if op_a in base:
            mutant = base.replace(op_a, op_b, 1)
        else:
            mutant = base.replace("return ", "return !", 1) if "return " in base else base.replace("0", "1", 1)
        rows.append({
            "pair_id": f"{prefix}-s4-pos-{idx:03d}",
            "language": "typescript",
            "slice": "s4_near_miss",
            "subgroup": "pure_rename",
            "label": 1,
            "source_id": f"{prefix}:s4:{name}:{idx}",
            "text_a": base,
            "text_b": renamed,
        })
        rows.append({
            "pair_id": f"{prefix}-s4-neg-{idx:03d}",
            "language": "typescript",
            "slice": "s4_near_miss",
            "subgroup": "single_site_mutant",
            "label": 0,
            "source_id": f"{prefix}:s4:{name}:{idx}",
            "text_a": base,
            "text_b": mutant,
        })

    # 20 s5_boilerplate (10 pos short clones, 10 neg unrelated short helpers)
    short_pos = [
        ("export function isEmpty(s) { return s.length === 0; }", "export const blank = (v) => v.length === 0;"),
        ("export function first(a) { return a[0]; }", "export const head = (xs) => xs[0];"),
        ("export function last(a) { return a[a.length - 1]; }", "export const tailItem = (xs) => xs[xs.length - 1];"),
        ("export function square(n) { return n * n; }", "export const sq = (x) => x * x;"),
        ("export function negate(b) { return !b; }", "export const invert = (flag) => !flag;"),
    ]
    short_neg = [
        ("export function isEmpty(s) { return s.length === 0; }", "export function getPort(env) { return Number(env.PORT || 8080); }"),
        ("export function first(a) { return a[0]; }", "export function nowSec() { return Math.floor(Date.now() / 1000); }"),
        ("export function last(a) { return a[a.length - 1]; }", "export function trimStr(s) { return s.trim().toLowerCase(); }"),
        ("export function square(n) { return n * n; }", "export function hasKey(o, k) { return Object.hasOwn(o, k); }"),
        ("export function negate(b) { return !b; }", "export function joinPath(a, b) { return `${a}/${b}`; }"),
    ]
    for idx in range(10):
        pa, pb = short_pos[idx % len(short_pos)]
        na, nb = short_neg[idx % len(short_neg)]
        c = f"// bp {idx}\n"
        rows.append({
            "pair_id": f"{prefix}-s5-pos-{idx:03d}",
            "language": "typescript",
            "slice": "s5_boilerplate",
            "subgroup": "short_clone",
            "label": 1,
            "source_id": f"{prefix}:s5:{idx}",
            "text_a": c + pa,
            "text_b": c + pb,
        })
        rows.append({
            "pair_id": f"{prefix}-s5-neg-{idx:03d}",
            "language": "typescript",
            "slice": "s5_boilerplate",
            "subgroup": "short_unrelated",
            "label": 0,
            "source_id": f"{prefix}:s5:{idx}",
            "text_a": c + na,
            "text_b": c + nb,
        })
    rng.shuffle(rows)
    return rows


def _build_structural_s4(language: str) -> list[dict]:
    """40 pairs (20 pos, 20 statement-level behavioral mutants outside 3-token veto)."""
    rows: list[dict] = []
    for idx in range(20):
        if language == "python":
            base = (
                f"def eval_record_{idx}(raw: str, scale: int, offset: int, min_v: int, max_v: int) -> int:\n"
                "    cleaned = raw.strip()\n"
                "    if not cleaned:\n"
                "        return 0\n"
                "    val = len(cleaned) * scale + offset\n"
                "    if val < min_v:\n"
                "        val = min_v\n"
                "    if val > max_v:\n"
                "        val = max_v\n"
                "    return val\n"
            )
            pos = (
                f"def eval_record_{idx}(text: str, mult: int, bias: int, lo: int, hi: int) -> int:\n"
                "    stripped = text.strip()\n"
                "    if not stripped:\n"
                "        return 0\n"
                "    score = len(stripped) * mult + bias\n"
                "    if score < lo:\n"
                "        score = lo\n"
                "    if score > hi:\n"
                "        score = hi\n"
                "    return score\n"
            )
            # Drops the early `return 0` guard -> statement-level behavioral divergence
            mutant = (
                f"def eval_record_{idx}(raw: str, scale: int, offset: int, min_v: int, max_v: int) -> int:\n"
                "    cleaned = raw.strip()\n"
                "    val = len(cleaned) * scale + offset\n"
                "    if val < min_v:\n"
                "        val = min_v\n"
                "    if val > max_v:\n"
                "        val = max_v\n"
                "    return val\n"
            )
        else:
            base = (
                f"pub fn eval_record_{idx}(raw: &str, scale: i32, offset: i32, min_v: i32, max_v: i32) -> i32 {{\n"
                "    let cleaned = raw.trim();\n"
                "    if cleaned.is_empty() { return 0; }\n"
                "    let mut val = (cleaned.len() as i32) * scale + offset;\n"
                "    if val < min_v {\n"
                "        val = min_v;\n"
                "    }\n"
                "    if val > max_v {\n"
                "        val = max_v;\n"
                "    }\n"
                "    val\n"
                "}\n"
            )
            pos = (
                f"pub fn eval_record_{idx}(text: &str, mult: i32, bias: i32, lo: i32, hi: i32) -> i32 {{\n"
                "    let stripped = text.trim();\n"
                "    if stripped.is_empty() { return 0; }\n"
                "    let mut score = (stripped.len() as i32) * mult + bias;\n"
                "    if score < lo {\n"
                "        score = lo;\n"
                "    }\n"
                "    if score > hi {\n"
                "        score = hi;\n"
                "    }\n"
                "    score\n"
                "}\n"
            )
            mutant = (
                f"pub fn eval_record_{idx}(raw: &str, scale: i32, offset: i32, min_v: i32, max_v: i32) -> i32 {{\n"
                "    let cleaned = raw.trim();\n"
                "    let mut val = (cleaned.len() as i32) * scale + offset;\n"
                "    if val < min_v {\n"
                "        val = min_v;\n"
                "    }\n"
                "    if val > max_v {\n"
                "        val = max_v;\n"
                "    }\n"
                "    val\n"
                "}\n"
            )
        rows.append({
            "pair_id": f"s4struct-{language}-pos-{idx:03d}",
            "language": language,
            "slice": "s4_structural",
            "subgroup": "early_exit_preserved",
            "label": 1,
            "source_id": f"s4struct:{language}:{idx}",
            "text_a": base,
            "text_b": pos,
        })
        rows.append({
            "pair_id": f"s4struct-{language}-neg-{idx:03d}",
            "language": language,
            "slice": "s4_structural",
            "subgroup": "early_exit_dropped",
            "label": 0,
            "source_id": f"s4struct:{language}:{idx}",
            "text_a": base,
            "text_b": mutant,
        })
    return rows


def _make_long_fn(language: str, idx: int, kind: str) -> str:
    """Generate realistic 50-75 line functions for long_context evaluation."""
    steps = 12 + (idx % 6)
    if language == "python":
        if kind == "pos_a":
            body = "\n".join(f"        acc += (row[{k}] * scale_{k % 3} + bias) // 2" for k in range(steps))
            return (
                f"def aggregate_pipeline_{idx}(rows: list[list[int]], scale_0: int, scale_1: int, scale_2: int, bias: int) -> list[int]:\n"
                "    results: list[int] = []\n"
                "    for row in rows:\n"
                "        if len(row) < 18:\n"
                "            continue\n"
                "        acc = 0\n"
                f"{body}\n"
                "        if acc < 0:\n"
                "            acc = 0\n"
                "        results.append(acc)\n"
                "    return results\n"
            )
        if kind == "pos_b":
            body = "\n".join(f"        total += (item[{k}] * mult_{k % 3} + offset) // 2" for k in range(steps))
            return (
                f"def compute_pipeline_{idx}(entries: list[list[int]], mult_0: int, mult_1: int, mult_2: int, offset: int) -> list[int]:\n"
                "    out: list[int] = []\n"
                "    for item in entries:\n"
                "        if len(item) < 18:\n"
                "            continue\n"
                "        total = 0\n"
                f"{body}\n"
                "        if total < 0:\n"
                "            total = 0\n"
                "        out.append(total)\n"
                "    return out\n"
            )
        body = "\n".join(f"        seen.add((row[{k}] ^ mask_{k % 3}) & 0xff)" for k in range(steps))
        return (
            f"def fingerprint_rows_{idx}(rows: list[list[int]], mask_0: int, mask_1: int, mask_2: int) -> set[int]:\n"
            "    seen: set[int] = set()\n"
            "    for row in rows:\n"
            "        if len(row) < 18:\n"
            "            continue\n"
            f"{body}\n"
            "    return seen\n"
        )
    # Rust
    if kind == "pos_a":
        body = "\n".join(f"        acc += (row[{k}] * scale_{k % 3} + bias) / 2;" for k in range(steps))
        return (
            f"pub fn aggregate_pipeline_{idx}(rows: &[Vec<i64>], scale_0: i64, scale_1: i64, scale_2: i64, bias: i64) -> Vec<i64> {{\n"
            "    let mut results = Vec::with_capacity(rows.len());\n"
            "    for row in rows {\n"
            "        if row.len() < 18 {\n"
            "            continue;\n"
            "        }\n"
            "        let mut acc = 0i64;\n"
            f"{body}\n"
            "        if acc < 0 {\n"
            "            acc = 0;\n"
            "        }\n"
            "        results.push(acc);\n"
            "    }\n"
            "    results\n"
            "}\n"
        )
    if kind == "pos_b":
        body = "\n".join(f"        total += (item[{k}] * mult_{k % 3} + offset) / 2;" for k in range(steps))
        return (
            f"pub fn compute_pipeline_{idx}(entries: &[Vec<i64>], mult_0: i64, mult_1: i64, mult_2: i64, offset: i64) -> Vec<i64> {{\n"
            "    let mut out = Vec::with_capacity(entries.len());\n"
            "    for item in entries {\n"
            "        if item.len() < 18 {\n"
            "            continue;\n"
            "        }\n"
            "        let mut total = 0i64;\n"
            f"{body}\n"
            "        if total < 0 {\n"
            "            total = 0;\n"
            "        }\n"
            "        out.push(total);\n"
            "    }\n"
            "    out\n"
            "}\n"
        )
    body = "\n".join(f"        seen.insert((row[{k}] ^ mask_{k % 3}) & 0xff);" for k in range(steps))
    return (
        f"pub fn fingerprint_rows_{idx}(rows: &[Vec<i64>], mask_0: i64, mask_1: i64, mask_2: i64) -> std::collections::HashSet<i64> {{\n"
        "    let mut seen = std::collections::HashSet::new();\n"
        "    for row in rows {\n"
        "        if row.len() < 18 {\n"
        "            continue;\n"
        "        }\n"
        f"{body}\n"
        "    }\n"
        "    seen\n"
        "}\n"
    )


def _build_long_context(language: str) -> list[dict]:
    rows: list[dict] = []
    cp = "#" if language == "python" else "//"
    for idx in range(20):
        a = _make_long_fn(language, idx, "pos_a")
        b = _make_long_fn(language, idx, "pos_b")
        n = _make_long_fn(language, idx, "neg")
        target = max(len(a), len(b), len(n)) + 40
        a = _pad_to_match(a, target, cp)
        b = _pad_to_match(b, target, cp)
        n = _pad_to_match(n, target, cp)
        rows.append({
            "pair_id": f"long-{language}-pos-{idx:03d}",
            "language": language,
            "slice": "long_context",
            "subgroup": "multi_step_pipeline",
            "label": 1,
            "source_id": f"long:{language}:{idx}",
            "text_a": a,
            "text_b": b,
        })
        rows.append({
            "pair_id": f"long-{language}-neg-{idx:03d}",
            "language": language,
            "slice": "long_context",
            "subgroup": "same_domain_hard_neg",
            "label": 0,
            "source_id": f"long:{language}:{idx}",
            "text_a": a,
            "text_b": n,
        })
    return rows


def _build_nl_code_retrieval() -> dict:
    """18 unique NL conceptual queries across Python/Rust/TS + 54 distinct symbol cards."""
    seeds = [
        ("python", "read utf8 lines with strict byte limit without growing memory", "io.stream.bounded_read", "def bounded_read(stream, max_bytes: int) -> bytes", "Read chunks up to byte ceiling and flag overflow.", "def bounded_read(stream, max_bytes: int) -> bytes:\n    buf = bytearray()\n    while len(buf) < max_bytes:\n        chunk = stream.read(min(4096, max_bytes - len(buf)))\n        if not chunk: break\n        buf.extend(chunk)\n    return bytes(buf)"),
        ("python", "retry failing remote call using exponential delay and random jitter", "net.backoff.call_with_retry", "def call_with_retry(fn, max_tries: int, base_s: float)", "Sleep with doubled interval plus jitter between failures.", "def call_with_retry(fn, max_tries: int, base_s: float):\n    for step in range(max_tries):\n        try:\n            return fn()\n        except RuntimeError:\n            time.sleep(base_s * (2 ** step) + random.uniform(0, 0.1))\n    raise RuntimeError('exhausted')"),
        ("python", "evict least recently accessed entries when cache exceeds capacity", "cache.lru.put_item", "def put_item(store: OrderedDict, k: str, v: object, cap: int)", "Insert or promote key and pop oldest item when full.", "def put_item(store: OrderedDict, k: str, v: object, cap: int):\n    if k in store:\n        store.move_to_end(k)\n    store[k] = v\n    if len(store) > cap:\n        store.popitem(last=False)"),
        ("python", "parse comma separated rows skipping blank lines and trimming cells", "csv.parse.read_rows", "def read_rows(raw: str) -> list[list[str]]", "Split lines, ignore empty rows, and strip whitespace around fields.", "def read_rows(raw: str) -> list[list[str]]:\n    out = []\n    for line in raw.splitlines():\n        if not line.strip(): continue\n        out.append([c.strip() for c in line.split(',')])\n    return out"),
        ("python", "compute running moving average over sliding numeric window", "stats.win.rolling_mean", "def rolling_mean(xs: list[float], width: int) -> list[float]", "Maintain prefix sum over window of fixed width.", "def rolling_mean(xs: list[float], width: int) -> list[float]:\n    if width <= 0 or width > len(xs): return []\n    s = sum(xs[:width])\n    out = [s / width]\n    for i in range(width, len(xs)):\n        s += xs[i] - xs[i - width]\n        out.append(s / width)\n    return out"),
        ("python", "flatten arbitrarily nested lists into single depth sequence", "col.iter.flatten_deep", "def flatten_deep(tree: list) -> list", "Recursively yield scalar elements from nested list structure.", "def flatten_deep(tree: list) -> list:\n    out = []\n    for item in tree:\n        if isinstance(item, list): out.extend(flatten_deep(item))\n        else: out.append(item)\n    return out"),
        ("rust", "convert 32-bit float embedding into little-endian half precision bytes", "vec.codec.pack_half", "pub fn pack_half(vec: &[f32]) -> Vec<u8>", "Quantise normalized float vector into IEEE binary16 byte buffer.", "pub fn pack_half(vec: &[f32]) -> Vec<u8> {\n    let mut out = Vec::with_capacity(vec.len() * 2);\n    for &v in vec { out.extend_from_slice(&f32_to_f16(v).to_le_bytes()); }\n    out\n}"),
        ("rust", "prevent symlink directory escape when opening user supplied relative path", "fs.guard.open_contained", "pub fn open_contained(root: &Path, rel: &str) -> Result<PathBuf>", "Canonicalize target and verify prefix stays inside root directory.", "pub fn open_contained(root: &Path, rel: &str) -> Result<PathBuf> {\n    let canon_root = std::fs::canonicalize(root)?;\n    let target = std::fs::canonicalize(canon_root.join(rel))?;\n    if !target.starts_with(&canon_root) { return Err(err_escape()); }\n    Ok(target)\n}"),
        ("rust", "merge lexical bm25 ranking with dense cosine using reciprocal rank fusion", "rank.hybrid.fuse_rrf", "pub fn fuse_rrf(lex: &[u64], dense: &[u64], k: f32) -> Vec<(u64, f32)>", "Combine two ranked id lists via 1 / (k + rank) score.", "pub fn fuse_rrf(lex: &[u64], dense: &[u64], k: f32) -> Vec<(u64, f32)> {\n    let mut scores = HashMap::new();\n    for (i, &id) in lex.iter().enumerate() { *scores.entry(id).or_insert(0.0) += 1.0 / (k + i as f32 + 1.0); }\n    for (i, &id) in dense.iter().enumerate() { *scores.entry(id).or_insert(0.0) += 1.0 / (k + i as f32 + 1.0); }\n    sort_desc(scores)\n}"),
        ("rust", "acquire non-blocking advisory file lock before swapping database file", "db.lock.acquire_flock", "pub fn acquire_flock(path: &Path) -> Result<File>", "Open lockfile and fail fast if another writer holds exclusive lock.", "pub fn acquire_flock(path: &Path) -> Result<File> {\n    let f = OpenOptions::new().create(true).write(true).open(path)?;\n    try_lock_exclusive(&f)?;\n    Ok(f)\n}"),
        ("rust", "split camel case and snake case identifier into lowercase search tokens", "tok.split.split_ident", "pub fn split_ident(raw: &str) -> Vec<String>", "Break identifier boundaries into normalized lowercase terms.", "pub fn split_ident(raw: &str) -> Vec<String> {\n    raw.split('_').filter(|s| !s.is_empty()).map(|s| s.to_ascii_lowercase()).collect()\n}"),
        ("rust", "compute 64-bit fnv1a content digest for deterministic deduplication", "hash.fnv.digest64", "pub fn digest64(bytes: &[u8]) -> u64", "Fold bytes using FNV-1a offset basis and prime multiplier.", "pub fn digest64(bytes: &[u8]) -> u64 {\n    let mut h: u64 = 0xcbf29ce484222325;\n    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }\n    h\n}"),
        ("typescript", "group array items into buckets keyed by selector function", "util.col.groupRecords", "export function groupRecords<T, K>(items: T[], pick: (x: T) => K): Map<K, T[]>", "Partition sequence into map buckets by derived key.", "export function groupRecords<T, K>(items: T[], pick: (x: T) => K): Map<K, T[]> {\n  const m = new Map<K, T[]>();\n  for (const x of items) { const k = pick(x); m.set(k, [...(m.get(k) ?? []), x]); }\n  return m;\n}"),
        ("typescript", "debounce rapid UI input events until idle window elapses", "ui.async.deferCall", "export function deferCall(fn: () => void, waitMs: number): () => void", "Clear pending timer and schedule callback after quiet interval.", "export function deferCall(fn: () => void, waitMs: number): () => void {\n  let id: ReturnType<typeof setTimeout> | undefined;\n  return () => { if (id) clearTimeout(id); id = setTimeout(fn, waitMs); };\n}"),
        ("typescript", "sanitize untrusted html text by escaping angle brackets and quotes", "sec.html.escapeText", "export function escapeText(raw: string): string", "Replace special markup characters with safe entity codes.", "export function escapeText(raw: string): string {\n  return raw.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/\"/g, '&quot;');\n}"),
        ("typescript", "parse query string parameters into dictionary of decoded strings", "http.url.parseQuery", "export function parseQuery(raw: string): Record<string, string>", "Strip leading question mark and decode key-value pairs.", "export function parseQuery(raw: string): Record<string, string> {\n  const out: Record<string, string> = {};\n  for (const [k, v] of new URLSearchParams(raw)) out[k] = v;\n  return out;\n}"),
        ("typescript", "deep freeze nested configuration object to prevent runtime mutation", "cfg.imm.deepFreeze", "export function deepFreeze<T extends object>(obj: T): Readonly<T>", "Recursively apply Object.freeze to all own object properties.", "export function deepFreeze<T extends object>(obj: T): Readonly<T> {\n  for (const v of Object.values(obj)) { if (v && typeof v === 'object') deepFreeze(v); }\n  return Object.freeze(obj);\n}"),
        ("typescript", "format byte count into human readable kilobyte or megabyte label", "fmt.size.formatBytes", "export function formatBytes(n: number): string", "Scale raw byte count by powers of 1024 with unit suffix.", "export function formatBytes(n: number): string {\n  const units = ['B', 'KB', 'MB', 'GB'];\n  let i = 0; while (n >= 1024 && i < units.length - 1) { n /= 1024; i += 1; }\n  return `${n.toFixed(1)} ${units[i]}`;\n}"),
    ]
    queries = []
    corpus = []
    for s_idx, (lang, q, qname, sig, doc, body) in enumerate(seeds):
        cid = f"code-{s_idx:02d}"
        corpus.append({"doc_id": cid, "language": lang, "text": f"{qname} {sig}\n{doc}\n{body}"})
        for d in range(2):
            corpus.append({
                "doc_id": f"{cid}-dist-{d}",
                "language": lang,
                "text": f"misc.helper_{s_idx}_{d} fn helper_{d}(x: i32) -> i32\nInternal state counter helper.\nfn helper_{d}(x: i32) -> i32 {{ x + {d + 1} }}",
            })
        queries.append({"query_id": f"qcode-{s_idx:02d}", "language": lang, "query": q, "relevant_ids": [cid]})
    return {"queries": queries, "corpus": corpus}


def _build_nl_memory_retrieval() -> dict:
    """16 unique NL queries (8 EN + 8 bilingual VI/EN) + 32 distinct synthetic engineering notes."""
    notes = [
        ("sqlite-wal-lock", "sqlite database locked wal checkpoint", "Always copy sqlite + -wal to a temp path before reading live app state."),
        ("metal-f16-drift", "metal cpu f16 cosine parity", "Metal f16 SDPA differs from CPU f32 by up to 0.009 cosine on 312 pairs."),
        ("tokenizer-truncation", "tokenizer json truncation cap", "Strip embedded truncation blocks from tokenizer.json so serving max_len applies."),
        ("http-timeout-pool", "connection pool timeout retry", "Set both connect and read timeouts on HTTP clients to avoid hung workers."),
        ("rust-borrow-split", "borrow checker mutable field split", "Split struct fields into disjoint references before mutating inside loops."),
        ("utf8-char-boundary", "utf8 slice panic multi-byte", "Never slice Rust &str by byte index without checking is_char_boundary."),
        ("otel-batch-flush", "telemetry flush shutdown drain", "Flush buffered metric exporters before process exit to prevent dropped tail spans."),
        ("css-token-contrast", "accessibility wcag contrast dark", "Ensure body text meets 4.5:1 contrast ratio on both light and dark surfaces."),
        ("cargo-lock-offline", "cargo locked offline allowlist", "Run cargo check --offline once to update Cargo.lock before --locked CI gates."),
        ("symlink-path-escape", "symlink traversal canonicalize", "Check symlink_metadata before canonicalize so dangling links never escape root."),
        ("ndjson-line-cap", "bounded stdin line memory", "Cap every NDJSON request line at 256 KiB before JSON deserialization."),
        ("matryoshka-renorm", "matryoshka truncation l2 norm", "Re-normalize truncated prefix vectors to unit L2 norm before f16 packing."),
        ("git-worktree-shared", "worktree shared memory database", "Share global and local memory.db across linked git worktrees automatically."),
        ("int8-lazy-embed", "int8 embedding table lazy dequant", "Keep embedding weights U8 on device and dequantize only looked-up token ids."),
        ("bi-pruning-layers", "block influence layer selection", "Drop lowest-influence layers via 1 - cos(h_in, h_out) and self-distill."),
        ("deterministic-order", "tie breaker deterministic sql", "Append qualname, file_path, line_start tie-breakers to every SQL ORDER BY."),
    ]
    en_queries = [
        "database is locked when opening sqlite while desktop app runs",
        "numeric drift between Apple GPU and CPU floating point inference",
        "sequence gets silently clipped even when passing larger max_len flag",
        "worker threads hang forever waiting on socket without deadline",
        "cannot borrow self as mutable more than once in loop",
        "string slicing panics on Vietnamese diacritics or emoji",
        "metrics missing at end of short-lived CLI invocation",
        "text unreadable on dark theme cards low contrast",
    ]
    vi_queries = [
        "lỗi Cargo.lock khi chạy --locked sau khi thêm workspace crate mới",
        "ngăn chặn symlink trỏ ra ngoài thư mục gốc của kho mã",
        "giới hạn bộ nhớ khi đọc từng dòng NDJSON từ stdin",
        "cắt ngắn vector Matryoshka cần chuẩn hóa lại độ dài L2",
        "chia sẻ cơ sở dữ liệu ghi chú giữa các git worktree liên kết",
        "giữ bảng embedding ở dạng INT8 và chỉ giải nén token được tra cứu",
        "cách chọn tầng giữ lại khi tỉa mô hình bằng Block Influence",
        "sắp xếp kết quả SQL ổn định giữa các lần build lại index",
    ]
    corpus = []
    queries = []
    for i, (k, tags, body) in enumerate(notes):
        nid = f"mem-{i:02d}"
        corpus.append({"doc_id": nid, "key": k, "tags": tags, "text": f"key={k} tags={tags}\n{body}"})
        corpus.append({
            "doc_id": f"{nid}-noise",
            "key": f"misc-note-{i}",
            "tags": "build ci cache",
            "text": f"key=misc-note-{i} tags=build ci cache\nRoutine artifact cleanup note {i}.",
        })
        q_text = en_queries[i] if i < 8 else vi_queries[i - 8]
        q_lang = "en" if i < 8 else "vi"
        queries.append({"query_id": f"qmem-{q_lang}-{i:02d}", "lang": q_lang, "query": q_text, "relevant_ids": [nid]})
    return {"queries": queries, "corpus": corpus}


def main() -> int:
    _write_jsonl(OUT_DIR / "js_mjs_all.jsonl", _build_js_or_ts_suite("js", _js_templates(), True))
    _write_jsonl(OUT_DIR / "ts_all.jsonl", _build_js_or_ts_suite("ts", _ts_templates(), False))
    _write_jsonl(OUT_DIR / "s4_structural_python.jsonl", _build_structural_s4("python"))
    _write_jsonl(OUT_DIR / "s4_structural_rust.jsonl", _build_structural_s4("rust"))
    _write_jsonl(OUT_DIR / "long_context_python.jsonl", _build_long_context("python"))
    _write_jsonl(OUT_DIR / "long_context_rust.jsonl", _build_long_context("rust"))
    (OUT_DIR / "nl_retrieval_code.json").write_text(
        json.dumps(_build_nl_code_retrieval(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "nl_retrieval_memory.json").write_text(
        json.dumps(_build_nl_memory_retrieval(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Generated v4 datasets in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
