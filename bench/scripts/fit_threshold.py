#!/usr/bin/env python3
"""Fit the decision threshold on the Dev-Calibration set only.

Objective: maximise balanced F1, i.e. the mean of the duplicate-class F1 and the
distinct-class F1. Plain F1 rewards a permissive threshold when duplicates are
scarce; balanced F1 trades the two errors symmetrically, which is what a
replacement decision needs.

The frozen bench suite is never read here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def f1(tp: int, fp: int, fn: int) -> float:
    if tp + fp + fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def confusion(scores: list[tuple[float, int]], threshold: float) -> tuple[int, int, int, int]:
    tp = fp = tn = fn = 0
    for score, label in scores:
        predicted = 1 if score >= threshold else 0
        if predicted and label:
            tp += 1
        elif predicted and not label:
            fp += 1
        elif not predicted and label:
            fn += 1
        else:
            tn += 1
    return tp, fp, tn, fn


def metrics(scores: list[tuple[float, int]], threshold: float) -> dict:
    tp, fp, tn, fn = confusion(scores, threshold)
    f1_dup = f1(tp, fp, fn)
    f1_distinct = f1(tn, fn, fp)
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = 0.0 if denom == 0 else (tp * tn - fp * fn) / denom
    return {
        "threshold": round(threshold, 4),
        "f1_duplicate": round(f1_dup, 4),
        "f1_distinct": round(f1_distinct, 4),
        "balanced_f1": round((f1_dup + f1_distinct) / 2, 4),
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "mcc": round(mcc, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def plateau_midpoint(scores: list[tuple[float, int]], candidates: list[float]) -> float:
    """Centre of the threshold interval that reaches the best balanced F1.

    A separable dev slice reaches its best score on a whole interval; taking the
    low edge would sit a hair above the hardest negative and generalise badly, so
    the plateau midpoint is used instead.
    """
    scored = [(t, metrics(scores, t)["balanced_f1"]) for t in candidates]
    best = max(value for _, value in scored)
    winners = [t for t, value in scored if value == best]
    return round((winners[0] + winners[-1]) / 2, 4)


def fit(scores: list[tuple[float, int]]) -> dict:
    unique = sorted({round(score, 4) for score, _ in scores})
    if not unique:
        return {"threshold": 0.5, "balanced_f1": 0.0, "n": 0}
    candidates = [round(unique[0] - 0.001, 4)]
    candidates += [round((a + b) / 2, 4) for a, b in zip(unique, unique[1:])]
    candidates.append(round(unique[-1] + 0.001, 4))
    best = plateau_midpoint(scores, candidates)
    result = metrics(scores, best)
    result["n"] = len(scores)
    result["positives"] = sum(1 for _, label in scores if label)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="per-pair JSONL from an arm on the dev set")
    parser.add_argument("--exclude-slices", nargs="*", default=[],
                        help="slices to drop before fitting (S4 is veto territory, not threshold territory)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.results).read_text(encoding="utf-8").splitlines() if line.strip()]
    by_language: dict[str, list[tuple[float, int]]] = {}
    for row in rows:
        if row.get("score") is None or row.get("parse_error"):
            continue
        if row.get("slice") in args.exclude_slices:
            continue
        by_language.setdefault(row["language"], []).append((float(row["score"]), int(row["label"])))
    report = {language: fit(scores) for language, scores in sorted(by_language.items())}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
