#!/usr/bin/env python3
"""Holm-Bonferroni adjustment over a family of paired bootstrap reports.

`bootstrap_delta.py` reports one raw McNemar p per comparison. Reading several of
them at once inflates the family-wise error rate, so the report pipeline feeds
every p in the family through here and quotes `p_holm`.

Usage:
    python3 bench/scripts/holm_adjust.py reports/*.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def holm(pvalues: list[float]) -> list[float]:
    """Step-down Holm adjustment, order preserved."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    m = len(pvalues)
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = round(running, 8)
    return adjusted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    args = parser.parse_args()
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.reports]
    raw = [float(report.get("mcnemar_p", 1.0)) for report in reports]
    adjusted = holm(raw)
    rows = []
    for report, p_raw, p_adj in zip(reports, raw, adjusted):
        rows.append({
            "language": report.get("language"),
            "slice": report.get("slice"),
            "delta_pp": report.get("delta_pp"),
            "p_raw": p_raw,
            "p_holm": p_adj,
            "significant": p_adj < 0.05,
        })
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
