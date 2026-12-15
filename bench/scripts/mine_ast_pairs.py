#!/usr/bin/env python3
"""Mine behaviour-preserving AST pairs and same-repo hard negatives, offline.

This is the scale-out half of the language factory: no LLM, no network beyond the
pinned corpora, and every emitted positive is proven equivalent by the same
differential harness the frozen suite uses. Transform families:

- `alpha_rename`: every local/parameter renamed (Type-2 clone),
- `invert_guard`: trailing `if not X: return` flipped into the positive guard,
- `swap_ifelse`: if/else branches exchanged with a negated test.

Negatives are same-repo, length-matched snippets with low identifier overlap, so
the model cannot separate the classes by repository or by size.

Usage:
    python3 bench/scripts/mine_ast_pairs.py --corpora bench/train/corpora.json \
        --out .tmp/data/mined/python_pairs.jsonl --language python
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import build_datasets as bd
import harness
from corpora import alpha_rename_python

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent


def invert_guard(text: str) -> str | None:
    """`if not X: return Y` -> `if X: return <rest>` is not local; flip the test instead."""
    return bd._invert_if_else(text)


def swap_ifelse(text: str) -> str | None:
    """Exchange the two branches of a single if/else and negate the test."""
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    target = next((node for node in ast.walk(tree)
                   if isinstance(node, ast.If) and node.orelse and not any(
                       isinstance(child, ast.If) for child in node.orelse)), None)
    if target is None:
        return None
    target.test = ast.UnaryOp(op=ast.Not(), operand=target.test)
    target.body, target.orelse = target.orelse, target.body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def rename_view(text: str) -> str | None:
    return alpha_rename_python(text, text)


FAMILIES = {
    "alpha_rename": rename_view,
    "invert_guard": invert_guard,
    "swap_ifelse": swap_ifelse,
}


def text_key(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpora", required=True)
    parser.add_argument("--corpus-root", default=str(BENCH / ".corpus"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--language", default="python")
    parser.add_argument("--neg-ratio", type=float, default=1.0)
    parser.add_argument("--limit-per-source", type=int, default=4)
    args = parser.parse_args()

    specs = json.loads(Path(args.corpora).read_text(encoding="utf-8"))[args.language]
    root = Path(args.corpus_root).resolve()
    sources, stats = bd.harvest(args.language, root, specs)
    print(f"harvested {len(sources)} {args.language} sources {stats}", flush=True)

    bases = {spec["dir"]: bd.ensure_corpus(root, spec) for spec in specs}
    by_repo: dict[str, list] = defaultdict(list)
    for source in sources:
        by_repo[source.repo].append(source)

    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    counter = 0
    for index, source in enumerate(sources):
        module = bd.python_module(bases[source.repo.split("/")[-1]], source.file) if args.language == "python" else None
        if module is None:
            continue
        emitted = 0
        for family, transform in FAMILIES.items():
            if emitted >= args.limit_per_source:
                break
            try:
                candidate = transform(source.text)
            except Exception:  # noqa: BLE001 - a hostile candidate must not abort mining
                continue
            if not candidate or candidate.strip() == source.text.strip():
                continue
            ok, reason = bd.verify_python(module, source.qualname, candidate)
            if not ok:
                continue
            key = (text_key(source.text), text_key(candidate))
            if key in seen:
                continue
            seen.add(key)
            counter += 1
            rows.append({
                "pair_id": f"mined-s1-{counter:06d}",
                "language": args.language,
                "slice": "s1_semantic",
                "subgroup": f"ast_{family}",
                "label": 1,
                "text_a": source.text,
                "text_b": candidate,
                "source_id": source.source_id,
                "source_repo": source.repo,
                "test_verified": True,
                "pair_kind": "positive",
            })
            emitted += 1

        # Hard negatives: same repo, comparable length, low identifier overlap.
        # At most `neg_ratio` negatives per positive of *this* source, so a source
        # with one transform cannot flood the corpus with negatives.
        if emitted and args.neg_ratio > 0:
            peers = [peer for peer in by_repo[source.repo]
                     if peer.source_id != source.source_id
                     and 0.7 <= bd.ratio(source.text, peer.text) <= 1.4
                     and bd.jaccard(source.text, peer.text) < 0.3]
            want = max(1, int(round(emitted * args.neg_ratio)))
            for peer in peers[:want]:
                key = (text_key(source.text), text_key(peer.text))
                if key in seen:
                    continue
                seen.add(key)
                counter += 1
                rows.append({
                    "pair_id": f"mined-s1-{counter:06d}",
                    "language": args.language,
                    "slice": "s1_semantic",
                    "subgroup": "hard_negative",
                    "label": 0,
                    "text_a": source.text,
                    "text_b": peer.text,
                    "source_id": f"{source.source_id}|{peer.source_id}",
                    "source_repo": source.repo,
                    "test_verified": True,
                    "pair_kind": "hard_negative",
                })
        if (index + 1) % 50 == 0:
            print(f"  {index+1}/{len(sources)} sources, {len(rows)} pairs", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n",
                   encoding="utf-8")
    positives = sum(1 for row in rows if row["label"] == 1)
    print(json.dumps({"pairs": len(rows), "positives": positives,
                      "negatives": len(rows) - positives, "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
