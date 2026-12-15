#!/usr/bin/env python3
"""Mine real-world before/after function rewrites from a local git repository.

All repository and file identifiers are anonymized in the emitted JSONL so no
internal paths or project names leak into training artifacts.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench" / "scripts"))
sys.path.insert(0, str(REPO / "scripts"))

from corpora import normalized_tokens, structural_change  # noqa: E402
from extract_rust import _match_brace  # noqa: E402
import generate_rewrites as gr  # noqa: E402

REFACTOR_RE = re.compile(
    r"\b(refactor|rewrite|clean|dedup|extract|simplify|unify|flatten|consolidate)\b",
    re.IGNORECASE,
)
TS_FN_RE = gr.TS_FN_RE


def _git(repo_dir: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else ""


def _extract_py_funcs(source: str) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out
    lines = source.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and hasattr(node, "end_lineno"):
            seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            arity = len(node.args.args) + len(node.args.posonlyargs) + len(node.args.kwonlyargs)
            out[node.name] = (seg, arity)
    return out


def _extract_ts_funcs(source: str) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    lines = source.splitlines()
    idx = 0
    while idx < len(lines):
        m = TS_FN_RE.match(lines[idx].strip())
        if not m:
            idx += 1
            continue
        name = m.group("name") or m.group("arrow")
        end = _match_brace(lines, idx)
        if end < 0 or (end - idx + 1) > 80:
            idx += 1
            continue
        seg = "\n".join(lines[idx : end + 1])
        out[name] = (seg, lines[idx].count(",") + (0 if "()" in lines[idx] else 1))
        idx = end + 1
    return out


def _jaccard(a: str, b: str) -> float:
    ta, tb = set(normalized_tokens(a)), set(normalized_tokens(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def mine_repo(
    repo_dir: Path,
    language: str,
    all_commits: bool,
    max_commits: int,
    seed: int,
) -> list[dict]:
    exts = (".py",) if language == "python" else (".ts", ".tsx", ".js", ".mjs")
    extract = _extract_py_funcs if language == "python" else _extract_ts_funcs
    log_out = _git(repo_dir, ["log", "--format=%H\t%P\t%s", f"-n{max_commits}"])
    commits: list[tuple[str, str, str]] = []
    for line in log_out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) < 3 or not parts[1]:
            continue
        sha, parents, subj = parts[0], parts[1].split()[0], parts[2]
        if all_commits or REFACTOR_RE.search(subj):
            commits.append((sha, parents, subj))

    candidates: list[dict] = []
    pool_funcs: list[str] = []
    seen_pairs: set[str] = set()

    for sha, parent, _subj in commits:
        changed = _git(repo_dir, ["diff", "--name-only", "--diff-filter=M", parent, sha]).splitlines()
        for rel in changed:
            if not rel.endswith(exts) or rel.endswith(".d.ts") or "test" in rel.lower():
                continue
            old_src = _git(repo_dir, ["show", f"{parent}:{rel}"])
            new_src = _git(repo_dir, ["show", f"{sha}:{rel}"])
            if not old_src or not new_src:
                continue
            old_fns = extract(old_src)
            new_fns = extract(new_src)
            for fn_text, _ in new_fns.values():
                if 20 <= len(normalized_tokens(fn_text)) <= 450:
                    pool_funcs.append(fn_text)
            for name, (old_text, old_arity) in old_fns.items():
                if name not in new_fns:
                    continue
                new_text, new_arity = new_fns[name]
                if old_arity != new_arity or old_text.strip() == new_text.strip():
                    continue
                ta, tb = len(normalized_tokens(old_text)), len(normalized_tokens(new_text))
                if not (20 <= ta <= 450 and 20 <= tb <= 450):
                    continue
                if min(ta, tb) / max(ta, tb) < 0.60:
                    continue
                jac = _jaccard(old_text, new_text)
                if not (0.15 <= jac <= 0.85):
                    continue
                if not structural_change(old_text, new_text, language):
                    continue
                pair_key = hashlib.sha256((old_text + "\n---\n" + new_text).encode()).hexdigest()
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                candidates.append({
                    "sha": sha[:8],
                    "key": pair_key[:12],
                    "jaccard": round(jac, 4),
                    "text_a": old_text,
                    "text_b": new_text,
                })

    rng = random.Random(seed)
    rows: list[dict] = []
    repo_tag = f"local/git-history-{'py' if language == 'python' else 'ts'}"
    pref = "gh-py" if language == "python" else "gh-ts"
    for idx, item in enumerate(candidates, 1):
        sid = f"git:{item['sha']}:{item['key']}"
        rows.append({
            "pair_id": f"{pref}-{idx:05d}-pos",
            "language": language,
            "slice": "s1_semantic",
            "subgroup": "git_refactor",
            "generator_family": "git_history",
            "label": 1,
            "source_repo": repo_tag,
            "source_commit": item["sha"],
            "source_id": sid,
            "test_verified": False,
            "token_jaccard": item["jaccard"],
            "text_a": item["text_a"],
            "text_b": item["text_b"],
        })
        neg_pool = [f for f in pool_funcs if f != item["text_a"] and f != item["text_b"]]
        if neg_pool:
            neg = rng.choice(neg_pool)
            rows.append({
                "pair_id": f"{pref}-{idx:05d}-neg",
                "language": language,
                "slice": "s1_semantic",
                "subgroup": "git_hard_negative",
                "generator_family": "git_history",
                "label": 0,
                "source_repo": repo_tag,
                "source_commit": item["sha"],
                "source_id": sid,
                "test_verified": False,
                "text_a": item["text_a"],
                "text_b": neg,
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--language", choices=["python", "typescript"], default="python")
    parser.add_argument("--all-commits", action="store_true")
    parser.add_argument("--max-commits", type=int, default=800)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = mine_repo(
        Path(args.repo_dir).resolve(),
        args.language,
        args.all_commits,
        args.max_commits,
        args.seed,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    pos = sum(1 for r in rows if r["label"] == 1)
    print(f"mined {out}: total={len(rows)} (pos={pos}, neg={len(rows)-pos})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
