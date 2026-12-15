#!/usr/bin/env python3
"""Audit the S4 near-miss slice: label mapping plus executable re-verification.

For every Python row the audit imports the pristine corpus module and re-runs the
same differential harness the build used:

- label `0` (mutant) must diverge from the pristine function,
- label `1` (verified clone control) must stay equivalent,
- the subgroup must agree with the label,
- the single-site veto must fire on every mutant and on no control.

Rust rows are re-checked statically only. The build persists `source_id` but not
the parameter and return types the Rust assert harness needs, so a Rust row
cannot be recompiled from the JSONL alone; the audit reports that explicitly
instead of guessing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import harness
from veto import single_site_veto

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
DATASETS = BENCH / "datasets"
CORPUS = BENCH / ".corpus"


def python_func_name(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("def ") or stripped.startswith("async def "):
            name = stripped.split("def ", 1)[1].split("(", 1)[0].strip()
            return name or None
    return None


def audit_python(row: dict) -> dict:
    """Re-run the differential harness on one Python S4 row."""
    parts = row["source_id"].split(":")
    repo_dir = row["source_repo"].split("/")[-1]
    rel_file = parts[2]
    name = python_func_name(row["text_a"])
    result = {"pair_id": row["pair_id"], "label": row["label"], "subgroup": row["subgroup"]}
    if name is None:
        return {**result, "ok": False, "reason": "no-def-in-text-a"}
    path = CORPUS / repo_dir / rel_file
    if not path.is_file():
        return {**result, "ok": False, "reason": f"missing-corpus-file:{rel_file}"}
    module = harness.import_corpus_module(path)
    if module is None:
        return {**result, "ok": False, "reason": "module-import-failed"}
    if getattr(module, name, None) is None:
        return {**result, "ok": False, "reason": f"missing-function:{name}"}
    pristine_ok, pristine_reason = harness.python_equivalent(module, name, row["text_a"])
    if not pristine_ok:
        return {**result, "ok": False, "reason": f"pristine-text-a-not-equivalent:{pristine_reason}"}
    ok_b, reason_b = harness.python_equivalent(module, name, row["text_b"])
    diverged = reason_b.startswith("diverged")
    veto = single_site_veto(row["text_a"], row["text_b"], "python")
    label_ok = (not ok_b and diverged) if row["label"] == 0 else ok_b
    subgroup_ok = row["subgroup"].startswith("mutant_") == (row["label"] == 0)
    veto_ok = veto == (row["label"] == 0)
    ok = label_ok and subgroup_ok and veto_ok
    return {
        **result, "ok": ok, "reason": reason_b, "veto": veto,
        "label_ok": label_ok, "subgroup_ok": subgroup_ok, "veto_ok": veto_ok,
    }


def audit_rust(row: dict) -> dict:
    """Static-only check: subgroup/label agreement and single-site veto coverage."""
    veto = single_site_veto(row["text_a"], row["text_b"], "rust")
    subgroup_ok = row["subgroup"].startswith("mutant_") == (row["label"] == 0)
    veto_ok = veto == (row["label"] == 0)
    same_text = row["text_a"].strip() == row["text_b"].strip()
    return {
        "pair_id": row["pair_id"], "label": row["label"], "subgroup": row["subgroup"],
        "ok": subgroup_ok and veto_ok and not same_text, "veto": veto,
        "label_ok": not same_text, "subgroup_ok": subgroup_ok, "veto_ok": veto_ok,
        "reason": "static-only: params/ret not persisted in dataset",
    }


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(BENCH / "results" / "audit-s4.json"))
    args = parser.parse_args()

    scratch = (HERE.parent.parent / ".tmp" / "probe-cwd").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)

    py_rows = load(DATASETS / "python_s4_near_miss.jsonl")
    rs_rows = load(DATASETS / "rust_s4_near_miss.jsonl")
    py_results = [audit_python(row) for row in py_rows]
    rs_results = [audit_rust(row) for row in rs_rows]

    failures = [r for r in py_results + rs_results if not r["ok"]]
    summary = {
        "python_rows": len(py_results),
        "python_ok": sum(1 for r in py_results if r["ok"]),
        "python_labels": dict(Counter(r["label"] for r in py_results)),
        "python_veto_hits": sum(1 for r in py_results if r.get("veto")),
        "rust_rows": len(rs_results),
        "rust_ok": sum(1 for r in rs_results if r["ok"]),
        "rust_verification": "static-only (params/ret not persisted)",
        "failures": failures,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "python": py_results, "rust": rs_results}, indent=2),
                   encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
