#!/usr/bin/env python3
"""Run judge arms over the Track A suite and write raw per-pair JSONL.

Arms:
- `eg-judge-metal` / `eg-judge-cpu`: `eg-judge similarity --stdin` batch.
- `eg-judge-serve`: one persistent `eg-judge serve --warmup` process per language.
- `hybrid`: the same Metal similarities plus a deterministic single-site veto.
- `llm:<slug>`: one Kaggle proxy model with prompt-only JSON output.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from veto import single_site_veto

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RESULTS = BENCH / "results"
# Proxy credentials and the Kaggle CLI stay outside the repo. The LLM arms read
# them from the environment, so the judge arms run on a clean checkout.
def _env_candidates() -> list[Path]:
    override = os.environ.get("KAGGLE_ENV_PATH")
    candidates = [Path(override)] if override else []
    candidates.append(Path.home() / ".config" / "engram" / "kaggle-eval.env")
    candidates.append(Path(__file__).resolve().parents[2].parent / "engram" / "bench" / "kaggle-eval" / ".env")
    return [c.resolve() for c in candidates]


ENV_PATH = next((c for c in _env_candidates() if c.is_file()), _env_candidates()[-1])
KAGGLE_BIN = Path(os.environ.get("KAGGLE_BIN", "kaggle"))
MODEL_ROOT = Path(os.environ.get("EG_ENGRAM_MODELS", Path.home() / ".engram" / "judge" / "models"))

PROMPT = """Decide whether two code snippets are semantic duplicates: they implement the same
observable behaviour, even when identifiers, control flow, or data structures differ.

Duplicate means a maintainer should replace one with the other.
Distinct means the behaviour differs (different result, different edge case, different side effect)
or the snippets are unrelated.

Language: {language}
Snippet A:
```
{text_a}
```
Snippet B:
```
{text_b}
```

Return one JSON object and nothing else:
{{"decision": "duplicate" | "distinct", "score": <float 0..1>}}"""


def load_pairs(args) -> list[dict]:
    rows = []
    for name in args.datasets:
        path = Path(name)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if args.slice:
        rows = [r for r in rows if r["slice"] in args.slice]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def checkpoint_dir_size_mb() -> float:
    if not MODEL_ROOT.is_dir():
        return 0.0
    return round(
        sum(p.stat().st_size for p in MODEL_ROOT.rglob("*") if p.is_file()) / (1024 * 1024), 2
    )


def parse_thresholds(spec: str, languages: list[str]) -> dict[str, float | None]:
    """`0.6` applies to every language; `python=0.75,rust=0.55` sets them apart."""
    out: dict[str, float | None] = {language: None for language in languages}
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "=" in part:
            language, value = part.split("=", 1)
            if language not in out:
                raise SystemExit(f"--threshold: unknown language {language!r}")
            out[language] = float(value)
        else:
            for language in out:
                out[language] = float(part)
    return out


def run_eg_stdin(pairs: list[dict], device: str, dtype: str, threshold: float | None = None) -> list[dict]:
    out = []
    by_lang: dict[str, list[dict]] = {}
    for row in pairs:
        by_lang.setdefault(row["language"], []).append(row)
    for language, group in by_lang.items():
        payload = "\n".join(
            json.dumps({"text_a": r["text_a"], "text_b": r["text_b"]}) for r in group
        ) + "\n"
        started = time.perf_counter()
        cmd = ["eg-judge", "similarity", "--stdin", "--language", language, "--device", device, "--dtype", dtype]
        per_lang = threshold.get(language) if isinstance(threshold, dict) else threshold
        if per_lang is not None:
            cmd += ["--threshold", f"{per_lang}"]
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = (time.perf_counter() - started) * 1000
        if proc.returncode != 0:
            raise SystemExit(f"eg-judge {device}/{language} failed: {proc.stderr[-400:]}")
        verdicts = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        for row, verdict in zip(group, verdicts):
            out.append({
                "pair_id": row["pair_id"], "arm": f"eg-judge-{device}", "language": language,
                "slice": row["slice"], "subgroup": row["subgroup"], "label": row["label"],
                "source_id": row.get("source_id", ""),
                "decision": verdict.get("decision"),
                "score": verdict.get("similarity"),
                "threshold": verdict.get("threshold"),
                "latency_ms": verdict.get("latency_ms"),
                "parse_error": False,
            })
    return out


def run_eg_serve(pairs: list[dict], device: str, dtype: str, threshold: float | None = None) -> list[dict]:
    """One persistent `serve --warmup` process per language; per-request latency."""
    out = []
    by_lang: dict[str, list[dict]] = {}
    for row in pairs:
        by_lang.setdefault(row["language"], []).append(row)
    for language, group in by_lang.items():
        cmd = ["eg-judge", "serve", "--language", language, "--device", device, "--dtype", dtype, "--warmup"]
        per_lang = threshold.get(language) if isinstance(threshold, dict) else threshold
        if per_lang is not None:
            cmd += ["--threshold", f"{per_lang}"]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        assert proc.stdin and proc.stdout
        try:
            wall_start = time.perf_counter()
            for row in group:
                started = time.perf_counter()
                proc.stdin.write(json.dumps({"language": language, "text_a": row["text_a"], "text_b": row["text_b"]}) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                latency = (time.perf_counter() - started) * 1000
                verdict = json.loads(line) if line.strip() else {}
                out.append({
                    "pair_id": row["pair_id"], "arm": "eg-judge-serve", "language": language,
                    "slice": row["slice"], "subgroup": row["subgroup"], "label": row["label"],
                    "source_id": row.get("source_id", ""),
                    "decision": verdict.get("decision"),
                    "score": verdict.get("similarity"),
                    "threshold": verdict.get("threshold"),
                    "latency_ms": round(latency, 2),
                    "parse_error": False,
                })
            wall = (time.perf_counter() - wall_start) * 1000
            print(f"serve {language}/{device}: {len(group)} pairs in {wall:.0f} ms")
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
    return out


def apply_hybrid(rows: list[dict], pairs_by_id: dict[str, dict]) -> list[dict]:
    for row in rows:
        source = pairs_by_id[row["pair_id"]]
        if single_site_veto(source["text_a"], source["text_b"], source["language"]):
            row["decision"] = "distinct"
            row["veto"] = True
    return rows


def run_llm(pairs: list[dict], slug: str, workers: int) -> list[dict]:
    # Imported lazily: the judge arms must run without `openai` installed.
    from llm_client import Proxy, extract_json

    proxy = Proxy(ENV_PATH)
    out: list[dict] = []

    def one(row: dict) -> dict:
        prompt = PROMPT.format(language=row["language"], text_a=row["text_a"], text_b=row["text_b"])
        call = proxy.ask(slug, prompt, max_tokens=768)
        parsed = extract_json(call.text)
        if parsed is None:
            # One forced-final retry keeps truncated reasoner output under 2%.
            retry = proxy.ask(
                slug,
                prompt + "\n\nReturn the JSON object now. No prose, no markdown.",
                max_tokens=768,
            )
            parsed = extract_json(retry.text)
            call = type(call)(**{**call.__dict__, "latency_ms": call.latency_ms + retry.latency_ms,
                                 "prompt_tokens": call.prompt_tokens + retry.prompt_tokens,
                                 "completion_tokens": call.completion_tokens + retry.completion_tokens,
                                 "error": retry.error or call.error})
        decision = None
        score = None
        if parsed:
            decision = str(parsed.get("decision", "")).strip().lower()
            try:
                score = float(parsed.get("score"))
            except (TypeError, ValueError):
                score = None
        return {
            "pair_id": row["pair_id"], "arm": f"llm:{slug}", "language": row["language"],
            "slice": row["slice"], "subgroup": row["subgroup"], "label": row["label"],
            "source_id": row.get("source_id", ""),
            "decision": decision if decision in ("duplicate", "distinct") else None,
            "score": score,
            "threshold": 0.5,
            "latency_ms": call.latency_ms,
            "prompt_tokens": call.prompt_tokens,
            "completion_tokens": call.completion_tokens,
            "parse_error": parsed is None or decision not in ("duplicate", "distinct"),
            "error": call.error,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, row): row["pair_id"] for row in pairs}
        done = 0
        for future in as_completed(futures):
            out.append(future.result())
            done += 1
            if done % 20 == 0:
                print(f"  {slug}: {done}/{len(pairs)}")
    out.sort(key=lambda r: r["pair_id"])
    return out


def quota_now() -> dict:
    """Kaggle spend snapshot for the LLM arms; empty when the client is absent."""
    try:
        from llm_client import quota
    except ModuleNotFoundError:
        return {}
    return quota(KAGGLE_BIN)


def spend_delta(before: dict, after: dict) -> dict:
    try:
        from llm_client import quota_delta_usd
    except ModuleNotFoundError:
        return {"daily_usd": 0.0, "monthly_usd": 0.0}
    return quota_delta_usd(before, after)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--slice", action="append", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="metal")
    parser.add_argument("--dtype", default="f16")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--threshold", default=None,
                        help="threshold override: '0.6' or 'python=0.75,rust=0.55'")
    parser.add_argument("--arm-label", default=None,
                        help="arm name written into every row (default: derived from --arm)")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    pairs = load_pairs(args)
    languages = sorted({row["language"] for row in pairs})
    threshold = parse_thresholds(args.threshold, languages) if args.threshold else None
    if args.swap:
        pairs = [{**row, "text_a": row["text_b"], "text_b": row["text_a"]} for row in pairs]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    before = quota_now()
    started = time.perf_counter()
    rows: list[dict] = []
    for run_index in range(args.repeat):
        if args.arm.startswith("llm:"):
            chunk = run_llm(pairs, args.arm.split(":", 1)[1], args.workers)
        elif args.arm == "eg-judge-serve":
            chunk = run_eg_serve(pairs, args.device, args.dtype, threshold)
        elif args.arm in ("eg-judge-metal", "eg-judge-cpu"):
            chunk = run_eg_stdin(pairs, args.device, args.dtype, threshold)
        elif args.arm == "hybrid":
            chunk = run_eg_stdin(pairs, args.device, args.dtype, threshold)
            by_id = {p["pair_id"]: p for p in pairs}
            chunk = apply_hybrid(chunk, by_id)
        else:
            raise SystemExit(f"unknown arm: {args.arm}")
        if args.arm_label:
            for row in chunk:
                row["arm"] = args.arm_label
        elif args.arm == "hybrid":
            for row in chunk:
                row["arm"] = "hybrid"
        for row in chunk:
            row["run"] = run_index
            row["swapped"] = bool(args.swap)
            row["key"] = f"{row['pair_id']}|{run_index}|{int(bool(args.swap))}"
        rows.extend(chunk)
    elapsed = (time.perf_counter() - started) * 1000
    after = quota_now()
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    veto_counts: dict[str, int] = {}
    for row in rows:
        if row.get("veto"):
            veto_counts[row["language"]] = veto_counts.get(row["language"], 0) + 1
    meta = {
        "arm": args.arm,
        "veto_count": veto_counts,
        "threshold": threshold,
        "pairs": len(pairs),
        "runs": args.repeat,
        "swap": args.swap,
        "wall_ms": round(elapsed, 1),
        "spend": spend_delta(before, after) if args.arm.startswith("llm:") else {},
        "disk_mb": checkpoint_dir_size_mb(),
        "out": str(out_path),
    }
    (out_path.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
