#!/usr/bin/env python3
"""Paired F1 delta with a bootstrap CI and an exact McNemar test.

Two arms must cover the same pair ids. F1 is computed for the duplicate class at
each arm's own recorded threshold; the CI resamples pairs (clustered by source)
and the McNemar test counts the discordant decisions only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from math import comb
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    return {row["pair_id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if row}


def f1(rows: list[dict]) -> float:
    tp = sum(1 for r in rows if r["label"] == 1 and r["decision"] == "duplicate")
    fp = sum(1 for r in rows if r["label"] == 0 and r["decision"] == "duplicate")
    fn = sum(1 for r in rows if r["label"] == 1 and r["decision"] != "duplicate")
    if tp + fp + fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--slice", required=True)
    parser.add_argument("--reps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    base, candidate = load(Path(args.base)), load(Path(args.candidate))
    ids = sorted(set(base) & set(candidate))
    pairs = [{**base[i], "pair_id": i} for i in ids if base[i]["language"] == args.language
             and base[i]["slice"] == args.slice]
    cand = {i: candidate[i] for i in ids}
    if not pairs:
        raise SystemExit("no overlapping pairs for that language/slice")

    n = len(pairs)
    base_f1 = f1(pairs)
    cand_rows = [cand[p["pair_id"]] for p in pairs]
    cand_f1 = f1(cand_rows)
    # McNemar counts pairs where only one arm is correct, not raw decision flips.
    def correct(row: dict) -> bool:
        return (row["decision"] == "duplicate") == (row["label"] == 1)

    b = sum(1 for p, q in zip(pairs, cand_rows) if correct(p) and not correct(q))
    c = sum(1 for p, q in zip(pairs, cand_rows) if not correct(p) and correct(q))

    # Cluster resampling: whole `source_id` groups move together, because pairs
    # from one source are not independent samples of code.
    clusters: dict[str, list[int]] = {}
    for index, row in enumerate(pairs):
        clusters.setdefault(row.get("source_id") or row["pair_id"], []).append(index)
    cluster_keys = sorted(clusters)

    rng = random.Random(args.seed)
    deltas = []
    for _ in range(args.reps):
        picked: list[int] = []
        for _ in range(len(cluster_keys)):
            picked.extend(clusters[cluster_keys[rng.randrange(len(cluster_keys))]])
        left = [pairs[i] for i in picked]
        right = [cand_rows[i] for i in picked]
        deltas.append(f1(right) - f1(left))
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas)) - 1]
    print(json.dumps({
        "language": args.language,
        "slice": args.slice,
        "n": n,
        "base_f1": round(base_f1, 4),
        "candidate_f1": round(cand_f1, 4),
        "delta_pp": round((cand_f1 - base_f1) * 100, 2),
        "ci95_pp": [round(lo * 100, 2), round(hi * 100, 2)],
        "clusters": len(cluster_keys),
        "discordant": {"base_only_correct": b, "candidate_only_correct": c},
        "mcnemar_p": round(mcnemar_exact(b, c), 6),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
