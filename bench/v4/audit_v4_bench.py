#!/usr/bin/env python3
"""Zero-leakage, syntax-validity, and length-balance audit for bench/v4/datasets/."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH / "scripts"))

from analyze_results import roc_auc  # noqa: E402
from corpora import normalized_tokens  # noqa: E402


def _norm(text: str) -> str:
    return " ".join(normalized_tokens(text))


def _load_frozen_texts() -> tuple[set[str], set[str]]:
    raw: set[str] = set()
    norm: set[str] = set()
    for folder in (BENCH / "datasets", BENCH / "dev" / "datasets"):
        for path in sorted(folder.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for side in (row["text_a"], row["text_b"]):
                    raw.add(side.strip())
                    norm.add(_norm(side))
    return raw, norm


def _check_length_balance(path: Path, rows: list[dict], out: dict) -> bool:
    by_slice: dict[str, list[dict]] = {}
    for row in rows:
        by_slice.setdefault(row["slice"], []).append(row)
    for sname, srows in by_slice.items():
        if sname not in ("s1_semantic", "long_context"):
            continue
        labels = [int(r["label"]) for r in srows]
        abs_diff = [abs(len(r["text_a"]) - len(r["text_b"])) for r in srows]
        ratio = [
            min(len(r["text_a"]), len(r["text_b"])) / max(len(r["text_a"]), len(r["text_b"]), 1)
            for r in srows
        ]
        auc_abs = roc_auc(abs_diff, labels)
        auc_ratio = roc_auc(ratio, labels)
        out[f"{path.name}:{sname}"] = {
            "n": len(srows),
            "auc_abs_diff": round(auc_abs, 4) if auc_abs is not None else None,
            "auc_ratio": round(auc_ratio, 4) if auc_ratio is not None else None,
        }
        if auc_ratio is not None and not (0.46 <= auc_ratio <= 0.54):
            print(f"FAIL length gate on {path.name}:{sname}: auc_ratio={auc_ratio:.4f}", file=sys.stderr)
            return False
    return True


def _check_python_syntax(path: Path, rows: list[dict]) -> bool:
    for row in rows:
        if row.get("language") != "python":
            continue
        for side in ("text_a", "text_b"):
            try:
                ast.parse(row[side])
            except SyntaxError as exc:
                print(f"FAIL Python SyntaxError in {path.name} {row['pair_id']} {side}: {exc}", file=sys.stderr)
                return False
    return True


def main() -> int:
    frozen_raw, frozen_norm = _load_frozen_texts()
    ds_dir = HERE / "datasets"
    raw_hits = 0
    norm_hits = 0
    length_report: dict[str, dict[str, float | None]] = {}

    for path in sorted(ds_dir.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for row in rows:
            for side in (row["text_a"], row["text_b"]):
                raw_hits += int(side.strip() in frozen_raw)
                norm_hits += int(_norm(side) in frozen_norm)
        if not _check_python_syntax(path, rows):
            return 1
        if not _check_length_balance(path, rows, length_report):
            return 1

    for rname in ("nl_retrieval_code.json", "nl_retrieval_memory.json"):
        queries = json.loads((ds_dir / rname).read_text(encoding="utf-8"))["queries"]
        if len({q["query"] for q in queries}) != len(queries):
            print(f"FAIL duplicate queries in {rname}", file=sys.stderr)
            return 1

    report = {
        "frozen_raw_collisions": raw_hits,
        "frozen_norm_collisions": norm_hits,
        "length_balance": length_report,
        "clean": raw_hits == 0 and norm_hits == 0,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
