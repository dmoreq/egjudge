#!/usr/bin/env python3
"""Offline half of the language factory: pairs, audits, and the Opt-3 header.

The pipeline pieces already exist under `bench/scripts` (corpus checkout, pair
generation, executable verification, leakage audit). This entry point wraps them
so a training corpus can be rebuilt with one command, and adds the one piece the
bench does not need: the bounded metadata header used by the `Opt-3` arms.

Subcommands:

    pairs   build a verified pair corpus from a pinned corpora map
    audit   zero-leakage + length-balance gate against the frozen bench suite
    header  emit deterministic 20-40 token metadata headers for a JSONL slice

Usage:
    python3 scripts/language_factory.py pairs --corpora bench/dev/corpora.json \
        --out .tmp/factory/datasets --corpus-root bench/.corpus
    python3 scripts/language_factory.py audit --candidate .tmp/factory/datasets
    python3 scripts/language_factory.py header --dataset bench/datasets/python_s1_semantic.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCH_SCRIPTS = REPO / "bench" / "scripts"
sys.path.insert(0, str(BENCH_SCRIPTS))

from corpora import normalized_tokens  # noqa: E402

MAX_HEADER_TOKENS = 40
MIN_HEADER_TOKENS = 12

PY_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
RS_CALL_RE = re.compile(r"\b([a-z_][A-Za-z0-9_]*)\s*(?:::\s*[A-Za-z0-9_]+\s*)?\(")
PY_CONTROL = {"if": "if", "for": "for", "while": "while", "try": "try", "raise": "raise", "return": "ret"}
RS_CONTROL = {"if": "if", "for": "for", "while": "while", "match": "match", "loop": "loop", "return": "ret"}


def _call_names(text: str, language: str) -> list[str]:
    pattern = PY_CALL_RE if language == "python" else RS_CALL_RE
    keywords = {"if", "for", "while", "match", "fn", "return", "print", "self"}
    seen: list[str] = []
    for match in pattern.finditer(text):
        name = match.group(1)
        if name in keywords or name in seen:
            continue
        seen.append(name)
    return seen


def _control_shape(text: str, language: str) -> list[str]:
    table = PY_CONTROL if language == "python" else RS_CONTROL
    counts: dict[str, int] = {}
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        slot = table.get(word)
        if slot:
            counts[slot] = counts.get(slot, 0) + 1
    return [f"{slot}x{count}" for slot, count in sorted(counts.items())]


def _parameter_list(text: str) -> str:
    """Text inside the first balanced parameter list, annotations included."""
    start = text.find("(")
    if start < 0:
        return ""
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index]
    return ""


def _arity(text: str, language: str) -> int:
    params = _parameter_list(text)
    return len([part for part in params.split(",") if part.strip()])


def _own_name(text: str) -> str:
    match = re.search(r"\b(?:def|fn)\s+([A-Za-z_][A-Za-z0-9_]*)", text)
    return match.group(1) if match else ""


def header_tokens(text: str, language: str) -> list[str]:
    """Bounded metadata header: name/arity, callees, control-flow skeleton."""
    own = _own_name(text)
    tokens = [f"arity{_arity(text, language)}"]
    tokens += [f"call:{name}" for name in _call_names(text, language) if name != own]
    tokens += [f"flow:{slot}" for slot in _control_shape(text, language)]
    return tokens[:MAX_HEADER_TOKENS]


def header_prefix(text: str, language: str, keep: float = 0.5, seed: int = 7) -> str:
    """Serve-time prefix for the Opt-3 arm.

    The dropout is *snippet level*, not token level: `keep` of snippets get the
    whole header and the rest get none. Dropping single header tokens produced
    prefixes no serving path can ever emit, so the model learned a distribution
    it would never see.
    """
    rng = random.Random(hashlib.sha256(f"{seed}:{hashlib.sha256(text.encode()).hexdigest()[:32]}".encode()).hexdigest())
    if rng.random() >= keep:
        return text
    header = " ".join(header_tokens(text, language))
    return f"{header}\n{text}" if header else text


def code_header(text: str, language: str, keep: float = 1.0, seed: int = 7) -> str:
    """Kept for callers that want a bare header; `keep` no longer thins tokens."""
    if keep < 1.0 and header_prefix(text, language, keep, seed) == text:
        return ""
    return " ".join(header_tokens(text, language))


def cmd_pairs(args) -> int:
    cmd = [
        sys.executable, str(BENCH_SCRIPTS / "build_datasets.py"),
        "--corpora-file", args.corpora,
        "--datasets-dir", args.out,
        "--corpus-root", args.corpus_root,
        "--max-llm-calls", str(args.llm_calls),
        "--seed", str(args.seed),
    ]
    print(" ".join(cmd))
    return subprocess.run(cmd, check=False).returncode


def cmd_audit(args) -> int:
    rc = subprocess.run(
        [sys.executable, str(BENCH_SCRIPTS / "leakage_check.py"),
         "--candidate", args.candidate, "--frozen", args.frozen, "--out", args.out],
        check=False,
    ).returncode
    if rc != 0:
        return rc
    report = json.loads(Path(args.out).read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    return 0


def cmd_header(args) -> int:
    rows = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    widths = []
    for row in rows:
        header = code_header(row["text_a"], row["language"], keep=args.keep, seed=args.seed)
        widths.append(len(normalized_tokens(header)))
        if args.show:
            print(f"{row['pair_id']}: {header}")
    out = {
        "rows": len(rows),
        "keep": args.keep,
        "tokens_p50": sorted(widths)[len(widths) // 2] if widths else 0,
        "tokens_max": max(widths) if widths else 0,
        "within_max": all(w <= MAX_HEADER_TOKENS for w in widths),
        "below_min": sum(1 for w in widths if w < MIN_HEADER_TOKENS),
    }
    print(json.dumps(out, indent=2))
    return 0 if out["within_max"] else 1


def cmd_mine(args) -> int:
    cmd = [
        sys.executable, str(BENCH_SCRIPTS / "mine_ast_pairs.py"),
        "--corpora", args.corpora,
        "--corpus-root", args.corpus_root,
        "--out", args.out,
        "--language", args.language,
        "--neg-ratio", str(args.neg_ratio),
        "--limit-per-source", str(args.limit_per_source),
    ]
    print(" ".join(cmd))
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    pairs = sub.add_parser("pairs", help="build a verified pair corpus")
    pairs.add_argument("--corpora", required=True)
    pairs.add_argument("--out", required=True)
    pairs.add_argument("--corpus-root", default=str(REPO / "bench" / ".corpus"))
    pairs.add_argument("--llm-calls", type=int, default=0)
    pairs.add_argument("--seed", type=int, default=7)
    pairs.set_defaults(func=cmd_pairs)

    audit = sub.add_parser("audit", help="zero-leakage gate against the frozen bench suite")
    audit.add_argument("--candidate", required=True)
    audit.add_argument("--frozen", default=str(REPO / "bench" / "datasets"))
    audit.add_argument("--out", default=str(REPO / ".tmp" / "factory" / "leakage.json"))
    audit.set_defaults(func=cmd_audit)

    mine = sub.add_parser("mine", help="mine AST-transform positives and hard negatives")
    mine.add_argument("--corpora", required=True)
    mine.add_argument("--corpus-root", default=str(REPO / "bench" / ".corpus"))
    mine.add_argument("--out", required=True)
    mine.add_argument("--language", default="python")
    mine.add_argument("--neg-ratio", type=float, default=1.0)
    mine.add_argument("--limit-per-source", type=int, default=4)
    mine.set_defaults(func=cmd_mine)

    header = sub.add_parser("header", help="emit Opt-3 metadata headers")
    header.add_argument("--dataset", required=True)
    header.add_argument("--limit", type=int, default=0)
    header.add_argument("--keep", type=float, default=1.0)
    header.add_argument("--seed", type=int, default=7)
    header.add_argument("--show", action="store_true")
    header.set_defaults(func=cmd_header)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
