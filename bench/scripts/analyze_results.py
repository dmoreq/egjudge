#!/usr/bin/env python3
"""Statistical analysis for the Track A suite.

Produces the per-language comparison matrix, paired 10,000-resample bootstrap
95% CIs, exact McNemar p-values with Holm-Bonferroni correction, symmetry and
repeatability flip rates, the generator self-preference audit, and the
cost/quality Pareto table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RESULTS = BENCH / "results"
REFERENCE = "eg-judge-metal"


def load_rows(paths: list[Path]) -> dict[str, dict[str, dict]]:
    by_arm: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("key") or row["pair_id"]
            by_arm[row["arm"]].setdefault(key, row)
    return by_arm


def load_meta(paths: list[Path]) -> dict[str, dict]:
    meta = {}
    for path in paths:
        candidate = path.with_suffix(".meta.json")
        if candidate.is_file():
            doc = json.loads(candidate.read_text())
            meta[doc["arm"]] = doc
    return meta


def load_labels(datasets: list[Path]) -> dict[str, dict]:
    labels = {}
    for path in datasets:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                labels[row["pair_id"]] = row
    return labels


def confusion(rows: list[dict], labels: dict[str, dict]) -> dict:
    tp = fp = tn = fn = 0
    for row in rows:
        label = labels[row["pair_id"]]["label"]
        decision = row.get("decision")
        positive = decision == "duplicate"
        if label == 1 and positive:
            tp += 1
        elif label == 1:
            fn += 1
        elif positive:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "mcc": mcc}


def roc_auc(scores: list[float], labels: list[int]) -> float | None:
    pairs = sorted(zip(scores, labels))
    if not pairs:
        return None
    ranks = [0.0] * len(pairs)
    idx = 0
    while idx < len(pairs):
        j = idx
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[idx][0]:
            j += 1
        avg = (idx + j) / 2 + 1
        for k in range(idx, j + 1):
            ranks[k] = avg
        idx = j + 1
    pos = sum(label for _, label in pairs)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    rank_sum = sum(rank for rank, (_, label) in zip(ranks, pairs) if label == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def auc_for(rows: list[dict], labels: dict[str, dict]) -> float | None:
    scored = [(r["score"], labels[r["pair_id"]]["label"]) for r in rows
              if isinstance(r.get("score"), (int, float)) and not r.get("parse_error")]
    return roc_auc([s for s, _ in scored], [l for _, l in scored])


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * pct / 100
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return values[int(k)]
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def bootstrap(rows: list[dict], labels: dict[str, dict], reference: list[dict], reps: int, seed: int) -> dict:
    """Paired cluster bootstrap over `source_id` blocks."""
    rng = random.Random(seed)
    blocks: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        blocks[row.get("source_id") or row["pair_id"]].append(row.get("key") or row["pair_id"])
    keys = sorted(blocks)
    by_key = {(r.get("key") or r["pair_id"]): r for r in rows}
    ref_by_id = {r.get("key") or r["pair_id"]: r for r in reference}
    deltas_f1, deltas_auc = [], []
    for _ in range(reps):
        picked = [rng.choice(keys) for _ in keys]
        ids = [key for block in picked for key in blocks[block]]
        sub = [by_key[key] for key in ids if key in by_key]
        ref_sub = [ref_by_id[key] for key in ids if key in ref_by_id]
        f1_arm = confusion(sub, labels)["f1"]
        f1_ref = confusion(ref_sub, labels)["f1"]
        deltas_f1.append(f1_arm - f1_ref)
        auc_arm, auc_ref = auc_for(sub, labels), auc_for(ref_sub, labels)
        if auc_arm is not None and auc_ref is not None:
            deltas_auc.append(auc_arm - auc_ref)
    return {
        "delta_f1_pp_ci": [round(percentile(deltas_f1, 2.5) * 100, 2), round(percentile(deltas_f1, 97.5) * 100, 2)],
        "delta_auc_ci": ([round(percentile(deltas_auc, 2.5), 3), round(percentile(deltas_auc, 97.5), 3)]
                         if deltas_auc else None),
    }


def mcnemar(rows_a: list[dict], rows_b: list[dict], labels: dict[str, dict]) -> dict:
    a = {(r.get("key") or r["pair_id"]): r for r in rows_a}
    b = {(r.get("key") or r["pair_id"]): r for r in rows_b}
    only_a = only_b = 0
    for pid, row_a in a.items():
        row_b = b.get(pid)
        if row_b is None:
            continue
        label = labels[row_a["pair_id"]]["label"]
        ok_a = (row_a.get("decision") == "duplicate") == (label == 1)
        ok_b = (row_b.get("decision") == "duplicate") == (label == 1)
        if ok_a and not ok_b:
            only_a += 1
        elif ok_b and not ok_a:
            only_b += 1
    n = only_a + only_b
    if n == 0:
        return {"b": only_a, "c": only_b, "p": 1.0}
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return {"b": only_a, "c": only_b, "p": min(1.0, 2 * tail)}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted = {}
    running = 0.0
    for idx, (name, p) in enumerate(ordered):
        value = min(1.0, (m - idx) * p)
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def flips(run_a: dict[str, dict], run_b: dict[str, dict]) -> dict:
    shared = [pid for pid in run_a if pid in run_b]
    if not shared:
        return {"n": 0, "rate": None}
    diff = sum(1 for pid in shared if run_a[pid].get("decision") != run_b[pid].get("decision"))
    return {"n": len(shared), "rate": round(diff / len(shared), 4)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--reps", type=int, default=10_000)
    parser.add_argument("--out", default=str(RESULTS / "track_a_report.md"))
    args = parser.parse_args()

    paths = [Path(p) for p in args.results]
    datasets = [Path(p) for p in args.datasets]
    by_arm = load_rows(paths)
    meta = load_meta(paths)
    labels = load_labels(datasets)
    arms = sorted(by_arm)
    languages = sorted({row["language"] for row in labels.values()})
    slices = ["s1_semantic", "s4_near_miss", "s5_boilerplate"]

    summary: dict = {"arms": {}, "tables": {}}
    primary = {
        arm: [r for r in by_arm[arm].values() if r.get("run", 0) == 0 and not r.get("swapped")]
        for arm in arms
    }
    ref = primary.get(REFERENCE) or primary.get("eg-judge-serve")
    header = ["Arm", "Lang", "Slice", "n", "F1", "AUC", "MCC", "P", "R", "p50 ms", "p95 ms", "parse err", "$/1k"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    detail_rows = []
    for arm in arms:
        rows = primary[arm]
        for language in languages:
            for slice_name in slices:
                subset = [r for r in rows if r["language"] == language and r["slice"] == slice_name]
                if not subset:
                    continue
                conf = confusion(subset, labels)
                auc_value = auc_for(subset, labels)
                latencies = [r["latency_ms"] for r in subset if isinstance(r.get("latency_ms"), (int, float))]
                errors = sum(1 for r in subset if r.get("parse_error"))
                spend = meta.get(arm, {}).get("spend", {}).get("daily_usd", 0.0)
                per_1k = (spend / len(rows) * 1000) if rows and spend else 0.0
                record = {
                    "arm": arm, "language": language, "slice": slice_name, "n": len(subset),
                    "f1": round(conf["f1"], 4), "auc": round(auc_value, 4) if auc_value is not None else None,
                    "mcc": round(conf["mcc"], 4), "precision": round(conf["precision"], 4),
                    "recall": round(conf["recall"], 4),
                    "p50_ms": percentile(latencies, 50), "p95_ms": percentile(latencies, 95),
                    "parse_error": errors / len(subset), "cost_per_1k": round(per_1k, 4),
                }
                detail_rows.append(record)
                lines.append("| " + " | ".join([
                    arm, language, slice_name, str(len(subset)),
                    f"{record['f1']:.3f}", "n/a" if record["auc"] is None else f"{record['auc']:.3f}",
                    f"{record['mcc']:.3f}", f"{record['precision']:.3f}", f"{record['recall']:.3f}",
                    "n/a" if record["p50_ms"] is None else f"{record['p50_ms']:.1f}",
                    "n/a" if record["p95_ms"] is None else f"{record['p95_ms']:.1f}",
                    f"{record['parse_error']:.1%}", f"{record['cost_per_1k']:.2f}",
                ]) + " |")

    # Paired deltas vs the reference arm, per language and slice.
    deltas = []
    pvalues = {}
    for arm in arms:
        if arm == REFERENCE or ref is None:
            continue
        for language in languages:
            for slice_name in slices:
                a_rows = [r for r in primary[arm] if r["language"] == language and r["slice"] == slice_name]
                r_rows = [r for r in ref if r["language"] == language and r["slice"] == slice_name]
                if not a_rows or not r_rows:
                    continue
                stats = bootstrap(a_rows, labels, r_rows, args.reps, seed=13)
                test = mcnemar(a_rows, r_rows, labels)
                key = f"{arm}|{language}|{slice_name}"
                pvalues[key] = test["p"]
                deltas.append({"arm": arm, "language": language, "slice": slice_name, **stats, **test})
    adjusted = holm(pvalues) if pvalues else {}
    for row in deltas:
        row["p_holm"] = round(adjusted.get(f"{row['arm']}|{row['language']}|{row['slice']}", 1.0), 6)

    # Symmetry and repeatability probes.
    symmetry = {}
    repeatability = {}
    for arm in arms:
        runs = sorted({r.get("run", 0) for r in by_arm[arm].values()})
        for language in languages:
            key = f"{arm}|{language}"
            normal = {(r["pair_id"]): r for r in by_arm[arm].values()
                      if r["language"] == language and r.get("run", 0) == 0 and not r.get("swapped")}
            swapped = {(r["pair_id"]): r for r in by_arm[arm].values()
                       if r["language"] == language and r.get("run", 0) == 0 and r.get("swapped")}
            if swapped:
                symmetry[key] = flips(normal, swapped)
            if len(runs) > 1:
                base = {r["pair_id"]: r for r in by_arm[arm].values()
                        if r["language"] == language and r.get("run", 0) == 0 and not r.get("swapped")}
                others = [{r["pair_id"]: r for r in by_arm[arm].values()
                           if r["language"] == language and r.get("run", 0) == run_index}
                          for run_index in runs[1:]]
                rates = [flips(base, other)["rate"] for other in others]
                rates = [r for r in rates if r is not None]
                repeatability[key] = round(statistics.mean(rates), 4) if rates else None

    # Generator self-preference audit on cross-family rewrites.
    audit = []
    for arm in arms:
        if not arm.startswith("llm:"):
            continue
        for language in languages:
            for family in ("anthropic", "google", "openai"):
                own = [r for r in primary[arm]
                       if r["language"] == language and r["subgroup"] == "cross_family_rewrite"
                       and labels[r["pair_id"]].get("generator_family") == family]
                other = [r for r in primary[arm]
                         if r["language"] == language and r["subgroup"] == "cross_family_rewrite"
                         and labels[r["pair_id"]].get("generator_family") not in (family, "none")]
                if not own or not other:
                    continue
                audit.append({
                    "arm": arm, "language": language, "family": family,
                    "f1_own": round(confusion(own, labels)["f1"], 4),
                    "f1_other": round(confusion(other, labels)["f1"], 4),
                    "n_own": len(own), "n_other": len(other),
                })

    pareto = []
    for arm in arms:
        rows = primary[arm]
        per_lang = {}
        for language in languages:
            subset = [r for r in rows if r["language"] == language]
            if subset:
                per_lang[language] = round(confusion(subset, labels)["f1"], 4)
        spend = meta.get(arm, {}).get("spend", {}).get("daily_usd", 0.0)
        pareto.append({
            "arm": arm, "f1_python": per_lang.get("python"), "f1_rust": per_lang.get("rust"),
            "spend_usd": spend,
            "cost_per_1k": round(spend / len(rows) * 1000, 4) if rows and spend else 0.0,
            "p95_ms": percentile([r["latency_ms"] for r in rows if isinstance(r.get("latency_ms"), (int, float))], 95),
            "disk_mb": meta.get(arm, {}).get("disk_mb"),
        })

    doc = ["# Track A results", "", "## Comparison matrix (protocol label in the arm name)", ""]
    doc.extend(lines)
    doc.extend(["", "## Paired deltas vs `" + REFERENCE + "`", "",
                "| Arm | Lang | Slice | ΔF1 pp (95% CI) | ΔAUC (95% CI) | McNemar b/c | p (Holm) |",
                "|---|---|---|---|---|---|---|"])
    for row in deltas:
        lo, hi = row["delta_f1_pp_ci"]
        if row["delta_auc_ci"] is None:
            auc_text = "n/a"
        else:
            auc_text = f"{row['delta_auc_ci'][0]:+.3f} [{row['delta_auc_ci'][0]:+.3f}, {row['delta_auc_ci'][1]:+.3f}]"
        doc.append(
            f"| {row['arm']} | {row['language']} | {row['slice']} | "
            f"{lo:+.2f} [{lo:+.1f}, {hi:+.1f}] | {auc_text} | "
            f"{row['b']}/{row['c']} | {row['p_holm']:.4g} |"
        )
    doc.extend(["", "## Symmetry (order-swap flip rate) and repeatability", "",
                "| Arm | Lang | Symmetry n | Flip rate | Repeatability flip rate |", "|---|---|---|---|---|"])
    for key in sorted(symmetry):
        arm, language = key.rsplit("|", 1)
        doc.append(f"| {arm} | {language} | {symmetry[key]['n']} | {symmetry[key]['rate']} | {repeatability.get(key, 'not measured')} |")
    doc.extend(["", "## Generator self-preference audit (cross-family rewrites only)", "",
                "| Arm | Lang | Generator family | F1 own-family | F1 other-family | n own | n other |",
                "|---|---|---|---|---|---|---|"])
    for row in audit:
        doc.append(f"| {row['arm']} | {row['language']} | {row['family']} | {row['f1_own']:.3f} | "
                   f"{row['f1_other']:.3f} | {row['n_own']} | {row['n_other']} |")
    doc.extend(["", "## Cost and quality", "",
                "| Arm | Python F1 | Rust F1 | Batch spend USD | $/1k pairs | p95 ms | Disk MB |",
                "|---|---|---|---|---|---|---|"])
    for row in pareto:
        doc.append(f"| {row['arm']} | {row['f1_python']} | {row['f1_rust']} | {row['spend_usd']} | "
                   f"{row['cost_per_1k']} | {row['p95_ms']} | {row['disk_mb']} |")

    out = Path(args.out)
    out.write_text("\n".join(doc) + "\n", encoding="utf-8")
    summary.update({"detail": detail_rows, "deltas": deltas, "symmetry": symmetry,
                    "repeatability": repeatability, "audit": audit, "pareto": pareto})
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(detail_rows[0]) if detail_rows else ["arm"])
        writer.writeheader()
        writer.writerows(detail_rows)
    print(f"wrote {out} ({len(detail_rows)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
