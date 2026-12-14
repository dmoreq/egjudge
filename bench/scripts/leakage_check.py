#!/usr/bin/env python3
"""Zero-leakage audit between a candidate dataset and the frozen bench suite.

Reports three collision classes, each must be `0` before a calibration or
training split may be used:

- `repo_collisions`: a repository appears on both sides (structural leak).
- `raw_hash_collisions`: an identical snippet text appears on both sides.
- `normalized_hash_collisions`: identical after keyword-normalised tokenisation,
  which catches a copy that only changed formatting.

Run: `python3 bench/scripts/leakage_check.py --candidate bench/dev/datasets --frozen bench/datasets`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from corpora import normalized_tokens

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent


def load_side(directory: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for path in sorted(directory.glob("*_all.jsonl")):
        language = path.name.split("_")[0]
        out[language] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


def texts(rows: list[dict]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for row in rows:
        out.append((row["pair_id"], row["text_a"]))
        out.append((row["pair_id"], row["text_b"]))
    return out


def normalized(text: str) -> str:
    return " ".join(normalized_tokens(text))


def audit(candidate: Path, frozen: Path) -> dict:
    left = load_side(candidate)
    right = load_side(frozen)
    report: dict = {"languages": {}, "repo_collisions": 0, "raw_hash_collisions": 0,
                    "normalized_hash_collisions": 0, "details": []}
    for language in sorted(set(left) & set(right)):
        cand_rows, frozen_rows = left[language], right[language]
        cand_repos = {row["source_repo"] for row in cand_rows}
        frozen_repos = {row["source_repo"] for row in frozen_rows}
        shared = sorted(cand_repos & frozen_repos)
        cand_raw = {row["text_a"].strip(): row["pair_id"] for row in cand_rows}
        cand_raw.update({row["text_b"].strip(): row["pair_id"] for row in cand_rows})
        cand_norm = {normalized(text): pair_id for pair_id, text in texts(cand_rows)}
        raw_hits = []
        norm_hits = []
        for pair_id, text in texts(frozen_rows):
            if text.strip() in cand_raw:
                raw_hits.append({"frozen": pair_id, "candidate": cand_raw[text.strip()]})
            key = normalized(text)
            if key in cand_norm:
                norm_hits.append({"frozen": pair_id, "candidate": cand_norm[key]})
        report["languages"][language] = {
            "candidate_pairs": len(cand_rows),
            "frozen_pairs": len(frozen_rows),
            "candidate_repos": sorted(cand_repos),
            "frozen_repos": sorted(frozen_repos),
            "repo_collisions": shared,
            "raw_hash_collisions": len(raw_hits),
            "normalized_hash_collisions": len(norm_hits),
        }
        report["repo_collisions"] += len(shared)
        report["raw_hash_collisions"] += len(raw_hits)
        report["normalized_hash_collisions"] += len(norm_hits)
        report["details"].extend(
            [{"kind": "repo", "language": language, "repo": repo} for repo in shared]
            + [{"kind": "raw", "language": language, **hit} for hit in raw_hits]
            + [{"kind": "normalized", "language": language, **hit} for hit in norm_hits]
        )
    report["clean"] = not (report["repo_collisions"] or report["raw_hash_collisions"]
                           or report["normalized_hash_collisions"])
    return report


def prune(candidate: Path, frozen: Path) -> int:
    """Remove candidate rows that share a repo, raw text or normalised text.

    Sibling projects vendor the same helper, so a repository-level split alone
    does not guarantee textual disjointness; the row has to go.
    """
    right = load_side(frozen)
    dropped = 0
    for path in sorted(candidate.glob("*_all.jsonl")):
        language = path.name.split("_")[0]
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        blocked_raw = {text.strip() for _, text in texts(right.get(language, []))}
        blocked_norm = {normalized(text) for _, text in texts(right.get(language, []))}
        blocked_repos = {row["source_repo"] for row in right.get(language, [])}
        kept = [
            row for row in rows
            if row["source_repo"] not in blocked_repos
            and row["text_a"].strip() not in blocked_raw
            and row["text_b"].strip() not in blocked_raw
            and normalized(row["text_a"]) not in blocked_norm
            and normalized(row["text_b"]) not in blocked_norm
        ]
        dropped += len(rows) - len(kept)
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in kept) + "\n",
                        encoding="utf-8")
        for slice_name in ("s1_semantic", "s4_near_miss", "s5_boilerplate"):
            subset = [r for r in kept if r["slice"] == slice_name]
            target = path.with_name(f"{language}_{slice_name}.jsonl")
            if target.exists():
                target.write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in subset) + "\n",
                                  encoding="utf-8")
    return dropped


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default=str(BENCH / "dev" / "datasets"))
    parser.add_argument("--frozen", default=str(BENCH / "datasets"))
    parser.add_argument("--out", default=str(BENCH / "dev" / "leakage.json"))
    parser.add_argument("--prune", action="store_true",
                        help="drop colliding rows from the candidate JSONL files, then re-audit")
    args = parser.parse_args()
    candidate, frozen = Path(args.candidate), Path(args.frozen)
    report = audit(candidate, frozen)
    if args.prune and not report["clean"]:
        dropped = prune(candidate, frozen)
        report = audit(candidate, frozen)
        report["pruned_rows"] = dropped
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "details"}
    print(json.dumps(summary, indent=2))
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
