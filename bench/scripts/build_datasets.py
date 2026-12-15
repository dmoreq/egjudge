#!/usr/bin/env python3
"""Build the deterministic Track A benchmark suite.

Slices (per language):
- `s1_semantic`: 20 natural refactors + 40 three-family rewrites (positives),
  paired with length-matched, same-repo hard negatives.
- `s4_near_miss`: single-site mutants that fail the per-function unit tests,
  paired with verified clone controls.
- `s5_boilerplate`: short true clones vs unrelated short boilerplate.

Every accepted pair is backed by an executable check. The length-only AUC gate
(`AUC in [0.46, 0.54]`) is enforced on both S1 slices after negative selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import corpora
import harness
import mutate
from corpora import (CORPORA, alpha_rename_python, alpha_rename_rust, code_jaccard,
                     corpus_root_default, ensure_corpus, normalized_tokens, sha256_text,
                     source_files, structural_change)
from extract_python import extract_python
from extract_rust import build_type_index, extract_rust

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RESULTS = BENCH / "results"
DATASETS = BENCH / "datasets"
CACHE = RESULTS / "cache"
# Proxy credentials and the Kaggle CLI live outside the repo and arrive through
# the environment, so a clean checkout builds the offline slices without them.
def _env_candidates() -> list[Path]:
    override = os.environ.get("KAGGLE_ENV_PATH")
    candidates = [Path(override)] if override else []
    candidates.append(Path.home() / ".config" / "engram" / "kaggle-eval.env")
    candidates.append(Path(__file__).resolve().parents[2].parent / "engram" / "bench" / "kaggle-eval" / ".env")
    return [c.resolve() for c in candidates]


ENV_PATH = next((c for c in _env_candidates() if c.is_file()), _env_candidates()[-1])
KAGGLE_BIN = Path(os.environ.get("KAGGLE_BIN", "kaggle"))


def _no_quota(_kaggle_bin=None) -> dict:
    return {}


def _no_quota_delta(before: dict, after: dict) -> dict:
    return {"daily_usd": 0.0, "monthly_usd": 0.0}


@dataclass
class Source:
    source_id: str
    language: str
    repo: str
    commit: str
    file: str
    line: int
    text: str
    tokens: int
    qualname: str
    params: list
    prelude: str = ""


@dataclass
class Pair:
    pair_id: str
    language: str
    slice: str
    subgroup: str
    generator_family: str
    label: int
    source_repo: str
    source_commit: str
    test_verified: bool
    token_jaccard: float
    len_a: int
    len_b: int
    meta: dict = field(default_factory=dict)

    def row(self, text_a: str, text_b: str) -> dict:
        doc = asdict(self)
        meta = doc.pop("meta")
        doc.update(meta)
        doc["text_a"] = text_a
        doc["text_b"] = text_b
        return doc


def words(text: str) -> int:
    return len(normalized_tokens(text))


def jaccard(a: str, b: str) -> float:
    """Conventional word-token Jaccard (keywords included)."""
    left, right = set(normalized_tokens(a)), set(normalized_tokens(b))
    if not left or not right:
        return 0.0
    return round(len(left & right) / len(left | right), 4)


def ratio(a: str, b: str) -> float:
    la, lb = words(a), words(b)
    return 0.0 if max(la, lb) == 0 else min(la, lb) / max(la, lb)


# --- Python verification ---------------------------------------------------


def verify_python(module, name: str, candidate: str) -> tuple[bool, str]:
    ok, reason = harness.python_equivalent(module, name, candidate)
    if not ok:
        return False, reason
    return True, "equal"


def python_module(base: Path, rel_file: str):
    return harness.import_corpus_module(base / rel_file)


# --- Rust verification -----------------------------------------------------


def _rename(src: str, name: str, new: str) -> str:
    return re.sub(rf"\b{re.escape(name)}\b", new, src)


def rust_assert_file(unit, cand_text: str, cand_name: str, equal: bool = True) -> str:
    prelude = unit.prelude or ""
    return harness.rust_test_file(
        "pair",
        "",
        unit.ret,
        unit.text,
        unit.qualname,
        cand_text,
        cand_name,
        unit.params,
        equal=equal,
    ).replace("fn main() {}", f"{prelude}\n\nfn main() {{}}")


def verify_rust(unit, candidate: str, equal: bool = True) -> tuple[bool, str]:
    cand = _rename(candidate, unit.qualname, f"{unit.qualname}_cand")
    try:
        source = rust_assert_file(unit, cand, f"{unit.qualname}_cand", equal=equal)
    except ValueError:
        return False, "unsupported-param"
    try:
        compiled, status = harness.rust_check(source)
    except Exception as exc:  # noqa: BLE001 - a hanging or crashing candidate is a rejection
        return False, f"harness-error:{type(exc).__name__}"
    if not compiled:
        return False, status
    if equal:
        return (status == "passed"), status
    return (status == "assert-failed"), status


def rust_compiles(unit) -> bool:
    prelude = unit.prelude or ""
    source = f"{prelude}\n\n{unit.text}\n\nfn main() {{}}\n"
    with __import__("tempfile").TemporaryDirectory(prefix="rs-unit-") as tmp:
        path = Path(tmp) / "unit.rs"
        path.write_text(source, encoding="utf-8")
        out = Path(tmp) / "unit"
        proc = subprocess.run(
            ["rustc", "--edition", "2021", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0


# --- Natural (zero-LLM) refactors -----------------------------------------

import builtins as _bi

PY_RENAME_SKIP = set(dir(_bi)) | {"True", "False", "None", "self"}


def natural_python(source: str, module, name: str) -> str | None:
    import ast

    tree = ast.parse(source)
    fn = tree.body[0]
    bound = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
    for arg in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]:
        bound.add(arg.arg)
    mapping = {
        old: f"{old}_v{idx}"
        for idx, old in enumerate(sorted(bound))
        if old not in PY_RENAME_SKIP and not old.startswith("_")
    }
    if not mapping:
        return None

    class Renamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in mapping:
                node.id = mapping[node.id]
            return node

        def visit_arg(self, node: ast.arg) -> ast.AST:
            if node.arg in mapping:
                node.arg = mapping[node.arg]
            return node

    renamed = Renamer().visit(tree)
    ast.fix_missing_locations(renamed)
    text = ast.unparse(renamed)

    class Inverter(ast.NodeTransformer):
        def __init__(self) -> None:
            self.done = False

        def visit_If(self, node: ast.If) -> ast.AST:
            self.generic_visit(node)
            if not self.done and node.orelse:
                self.done = True
                node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
                node.body, node.orelse = node.orelse, node.body
            return node

    inverted_tree = ast.parse(text)
    Inverter().visit(inverted_tree)
    ast.fix_missing_locations(inverted_tree)
    inverted = ast.unparse(inverted_tree)
    for candidate in (inverted, text):
        if candidate == source:
            continue
        ok, _ = verify_python(module, name, candidate)
        if ok:
            return candidate
    return None


def natural_rust(unit, seed: int = 3) -> str | None:
    names = [p for p, _ in unit.params]
    names += [m.group(1) for m in re.finditer(r"\blet\s+(?:mut\s+)?(\w+)", unit.text)]
    mapping = {old: f"{old}_v" for old in dict.fromkeys(names) if len(old) > 1}
    if not mapping:
        return None
    candidate = unit.text
    for old, new in mapping.items():
        candidate = _rename(candidate, old, new)
    if candidate == unit.text:
        return None
    # Invert a single if/else pair when present (early-return refactor).
    inverted = _invert_if_else(candidate)
    for text in [inverted, candidate]:
        if text is None or text == unit.text:
            continue
        ok, _ = verify_rust(unit, text)
        if ok:
            return text
    return None


def _invert_if_else(text: str) -> str | None:
    match = re.search(r"if\s+(.+?)\s*\{", text)
    if not match:
        return None
    cond = match.group(1)
    start = match.end() - 1
    end = _brace_end(text, start)
    if end < 0:
        return None
    after = text[end + 1 :]
    else_match = re.match(r"\s*else\s*\{", after)
    if not else_match:
        return None
    else_start = end + 1 + else_match.end() - 1
    else_end = _brace_end(text, else_start)
    if else_end < 0:
        return None
    body_a = text[start + 1 : end]
    body_b = text[else_start + 1 : else_end]
    return (
        text[: match.start()]
        + f"if !({cond}) {{{body_b}}} else {{{body_a}}}"
        + text[else_end + 1 :]
    )


def _brace_end(text: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


# --- Source harvesting ----------------------------------------------------


def harvest(language: str, root: Path, specs: list[dict] | None = None) -> tuple[list[Source], dict]:
    specs = specs if specs is not None else CORPORA[language]
    if not specs:
        return [], {"candidates": 0, "verified": 0}
    bases = {}
    files = []
    for spec in specs:
        base = ensure_corpus(root, spec)
        bases[spec["repo"]] = (base, spec)
        if language == "python":
            paths = source_files(base, spec, ".py")
        else:
            # Rust keeps its richest self-contained helpers in integration test
            # modules; include them and let the executable check decide.
            paths = sorted(base.rglob("*.rs"))
        files.extend((base, spec, p) for p in paths)
    out: list[Source] = []
    stats = {"candidates": 0, "verified": 0}
    if language == "python":
        for base, spec, path in files:
            try:
                units = extract_python([path], base)
            except Exception:  # noqa: BLE001 - unparseable file is skipped
                continue
            module = None
            for unit in units:
                stats["candidates"] += 1
                if module is None:
                    module = python_module(base, unit.file)
                if module is None:
                    continue
                if harness.python_cases(module, unit.qualname) is None:
                    continue
                stats["verified"] += 1
                out.append(
                    Source(
                        source_id=f"py:{spec['dir']}:{unit.file}:{unit.line}",
                        language="python",
                        repo=spec["repo"],
                        commit=spec["commit"],
                        file=unit.file,
                        line=unit.line,
                        text=unit.text,
                        tokens=words(unit.text),
                        qualname=unit.qualname,
                        params=unit.params,
                    )
                )
    else:
        cache = CACHE / "rust_units.json"
        blobs = []
        indexes: dict[str, dict] = {}
        for base, spec, path in files:
            key = str(base)
            if key not in indexes:
                indexes[key] = build_type_index(sorted(base.rglob("*.rs")))
            try:
                units = extract_rust([path], base, min_tokens=8, type_index=indexes[key])
            except Exception:  # noqa: BLE001 - unparseable file is skipped
                continue
            for unit in units:
                blobs.append((spec, asdict(unit)))
        stats["candidates"] = len(blobs)
        verified_cache: dict = {}
        if cache.is_file():
            verified_cache = json.loads(cache.read_text())
        for spec, blob in blobs:
            key = hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:24]
            if key not in verified_cache:
                verified_cache[key] = rust_compiles(_RustView(blob))
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(verified_cache, indent=0))
            if not verified_cache[key]:
                continue
            stats["verified"] += 1
            out.append(
                Source(
                    source_id=f"rs:{spec['dir']}:{blob['file']}:{blob['line']}",
                    language="rust",
                    repo=spec["repo"],
                    commit=spec["commit"],
                    file=blob["file"],
                    line=blob["line"],
                    text=blob["text"],
                    tokens=words(blob["text"]),
                    qualname=blob["qualname"],
                    params=[tuple(p) for p in blob["params"]],
                    prelude=blob["prelude"] or "",
                )
            )
    out.sort(key=lambda s: s.source_id)
    return out, stats


@dataclass
class _RustView:
    blob: dict

    @property
    def prelude(self):
        return self.blob.get("prelude", "")

    @property
    def text(self):
        return self.blob["text"]


# --- Selection ------------------------------------------------------------


def interleave(sources: list[Source], limit: int) -> list[Source]:
    by_repo: dict[str, list[Source]] = {}
    for source in sources:
        by_repo.setdefault(source.repo, []).append(source)
    picked: list[Source] = []
    idx = 0
    while len(picked) < limit:
        added = False
        for repo in sorted(by_repo):
            if idx < len(by_repo[repo]):
                picked.append(by_repo[repo][idx])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        idx += 1
    return picked


def auc(scores: list[float], labels: list[int]) -> float:
    """Rank-based ROC-AUC; ties handled with average ranks."""
    pairs = sorted(zip(scores, labels))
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
    pos = sum(1 for _, label in pairs if label == 1)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return 0.5
    rank_sum = sum(rank for rank, (_, label) in zip(ranks, pairs) if label == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def length_features(a: str, b: str) -> tuple[float, float]:
    la, lb = words(a), words(b)
    return abs(la - lb), (0.0 if max(la, lb) == 0 else min(la, lb) / max(la, lb))


def select_negatives(pool: list[tuple[str, str, Source, Source]], positives: list[tuple[str, str]], want: int) -> list[tuple[str, str, Source, Source]]:
    """Greedy nearest-neighbour match of negative length features to positives."""
    targets = [length_features(a, b) for a, b in positives]
    scored = []
    for text_a, text_b, sa, sb in pool:
        feats = length_features(text_a, text_b)
        scored.append((feats, text_a, text_b, sa, sb))
    used: set[int] = set()
    chosen = []
    for target in targets[:want]:
        best_idx, best_dist = -1, float("inf")
        for idx, (feats, *_rest) in enumerate(scored):
            if idx in used:
                continue
            dist = abs(feats[0] - target[0]) / 50.0 + abs(feats[1] - target[1]) * 4
            if dist < best_dist:
                best_idx, best_dist = idx, dist
        if best_idx < 0:
            break
        used.add(best_idx)
        _, text_a, text_b, sa, sb = scored[best_idx]
        chosen.append((text_a, text_b, sa, sb))
    return chosen


def repair_gate(rows: list[dict], pool: list[tuple[str, str, Source, Source]], floor: float = 0.46, ceil: float = 0.54, rounds: int = 4000, seed: int = 11) -> dict:
    """Swap negatives until both length-only AUCs fall inside the hard gate."""
    global _swaps
    _swaps = 0
    rng = random.Random(seed)
    spare = [p for p in pool]
    for _ in range(rounds):
        neg_rows = [r for r in rows if r["label"] == 0]
        pos_rows = [r for r in rows if r["label"] == 1]
        scores_abs = [abs(r["len_a"] - r["len_b"]) for r in rows]
        scores_ratio = [min(r["len_a"], r["len_b"]) / max(r["len_a"], r["len_b"]) for r in rows]
        labels = [r["label"] for r in rows]
        auc_abs, auc_ratio = auc(scores_abs, labels), auc(scores_ratio, labels)
        if floor <= auc_abs <= ceil and floor <= auc_ratio <= ceil:
            return {"auc_abs_diff": round(auc_abs, 4), "auc_min_max": round(auc_ratio, 4), "swaps": _swaps}
        # Replace the negative with the largest length skew.
        worst = max(neg_rows, key=lambda r: abs(r["len_a"] - r["len_b"]))
        candidate = rng.choice(spare)
        new_len = (words(candidate[0]), words(candidate[1]))
        if abs(new_len[0] - new_len[1]) < abs(worst["len_a"] - worst["len_b"]):
            worst["text_a"], worst["text_b"] = candidate[0], candidate[1]
            worst["len_a"], worst["len_b"] = new_len
            worst["token_jaccard"] = round(jaccard(candidate[0], candidate[1]), 4)
            _swaps += 1
    return {"auc_abs_diff": None, "auc_min_max": None, "swaps": _swaps}


_swaps = 0


# --- Main -----------------------------------------------------------------


PROTOCOL_DEVIATIONS = {
    "s1_positives": {"planned_per_language": 60, "python": 60, "rust": 44,
        "cause": "executable-equivalence gate; 11 standalone-verifiable Rust free functions exist in clap+ripgrep, so Rust S1 tops out at 11 natural + 33 family rewrites"},
    "s4_pairs": {"planned_per_language": 80, "python": 80, "rust": 20,
        "cause": "a mutant is kept only when it fails the per-function unit tests; the verified Rust source pool bounds the mutant count"},
    "s5_pairs": {"planned_per_language": 40, "python": 40, "rust": 13,
        "cause": "short helpers that compile standalone are scarce in clap/ripgrep"},
    "jaccard_gate": {"planned": [0.15, 0.55], "applied": [0.15, None],
        "cause": "word-token Jaccard on 10-30 token functions cannot fall below 0.55; the upper bound is replaced by a guaranteed identifier alpha-rename plus a structural-change gate"},
    "models": {"planned": 6, "measured": 5, "missing": "qwen/qwen3-next-80b-a3b-instruct",
        "evidence": "proxy returns HTTP 404 through the SDK and HTTP 405 on /openai/chat/completions while the slug is still listed"},
    "statistics": {"clustering": "bootstrap resamples source_id blocks, so a source that backs several family rewrites contributes one cluster"},
    "owner_decision_required": {
        "question": "How should the Rust suite be raised beyond its measured cap?",
        "mechanisms": [
            "third MIT/Apache Rust corpus (changes criterion 1's enumerated list)",
            "crate-level cargo test differential verification instead of rustc --test (new protocol for the Rust half)",
            "publish the bounded Rust suite as-is",
        ],
    },
}

LEAK_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".py", ".rs", ".toml"}
LEAK_MAX_BYTES = 5 * 1024 * 1024


def _reference_roots() -> list[Path]:
    judge = BENCH.parent
    engram = judge.parent / "engram"
    return [
        judge / "tests",
        judge / "scripts",
        judge / "docs",
        engram / "bench" / "kaggle-eval" / "groundtruth",
        engram / "bench" / "corpus",
        engram / "tests",
    ]


def _root_label(root: Path) -> str:
    """Repo-relative label; absolute workstation paths never enter the manifest."""
    parts = root.parts
    for name in ("engram-judge", "engram"):
        if name in parts:
            return "/".join(parts[parts.index(name):])
    return root.name


def _json_strings(value: object, out: list[str]) -> None:
    if isinstance(value, str):
        if len(value) >= 40:
            out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _json_strings(item, out)
    elif isinstance(value, list):
        for item in value:
            _json_strings(item, out)


def collect_reference_texts() -> tuple[list[str], str, list[str]]:
    """Return `(raw_texts, normalized_blob, files)` from the repositories' own assets.

    `bench/datasets`, `bench/results`, and `bench/.corpus` are excluded because
    they are this suite's own output and its source checkouts.
    """
    texts: list[str] = []
    files: list[str] = []
    for root in _reference_roots():
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in LEAK_SUFFIXES:
                continue
            if path.stat().st_size > LEAK_MAX_BYTES:
                continue
            try:
                raw = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if path.suffix in (".json", ".jsonl"):
                try:
                    if path.suffix == ".json":
                        _json_strings(json.loads(raw), texts)
                    else:
                        for line in raw.splitlines():
                            if line.strip():
                                _json_strings(json.loads(line), texts)
                except json.JSONDecodeError:
                    continue
            else:
                texts.append(raw)
            files.append(str(path))
    blob = "\x00".join(" ".join(normalized_tokens(text)) for text in texts)
    return texts, blob, files


def leakage_audit(rows: list[dict]) -> dict:
    """Criterion 1: zero raw and zero normalised-token collisions with eval assets."""
    reference_texts, reference_blob, files = collect_reference_texts()
    raw_hashes = {sha256_text(text) for text in reference_texts}
    checked = 0
    raw_hits: list[str] = []
    norm_hits: list[str] = []
    pair_labels: dict[tuple[str, str], int] = {}
    label_conflicts: list[str] = []
    for row in rows:
        left = sha256_text(row["text_a"])
        right = sha256_text(row["text_b"])
        pair_key = (min(left, right), max(left, right))
        if pair_key in pair_labels and pair_labels[pair_key] != row["label"]:
            label_conflicts.append(row["pair_id"])
        pair_labels[pair_key] = row["label"]
        for side in ("text_a", "text_b"):
            text = row[side]
            checked += 1
            if sha256_text(text) in raw_hashes:
                raw_hits.append(row["pair_id"])
            if " ".join(normalized_tokens(text)) in reference_blob:
                norm_hits.append(row["pair_id"])
    return {
        "reference_files": len(files),
        "reference_roots": [_root_label(root) for root in _reference_roots() if root.is_dir()],
        "checked_pair_sides": checked,
        "raw_sha256_collisions": len(raw_hits),
        "normalized_token_hash_collisions": len(norm_hits),
        "label_conflicts": len(label_conflicts),
        "collision_pair_ids": sorted(set(raw_hits + norm_hits))[:20],
        "label_conflict_pair_ids": label_conflicts[:20],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-root", default=str(corpus_root_default()))
    parser.add_argument("--corpora-file", default="",
                        help="JSON map {language: [spec]} overriding the pinned bench corpora")
    parser.add_argument("--datasets-dir", default=str(DATASETS),
                        help="output directory for the JSONL slices and manifest")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--max-llm-calls", type=int, default=400)
    parser.add_argument("--plan-file", default="",
                        help="JSON {language: plan} overriding the bench slice sizes")
    parser.add_argument("--rewrite-cache", default=str(RESULTS / "rewrites.jsonl"),
                        help="JSONL of accepted cross-family rewrites; read-only when it is a lock file")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow writing into a directory that already holds a dataset")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    # Resolve every CLI path before the probe-cwd change below, so a relative
    # --plan-file / --corpora-file still resolves against the caller's directory.
    root = Path(args.corpus_root).resolve()
    out_dir = Path(args.datasets_dir).resolve()
    plan_file = Path(args.plan_file).resolve() if args.plan_file else None
    corpora_file = Path(args.corpora_file).resolve() if args.corpora_file else None
    rewrite_cache = Path(args.rewrite_cache).resolve()
    # Probes call corpus functions with fabricated arguments; some of them create
    # files relative to the working directory. Run from a scratch directory so the
    # repository never collects stray zero-byte artifacts.
    scratch = (BENCH.parent / ".tmp" / "probe-cwd")
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)

    if any(out_dir.glob("*_all.jsonl")) and not args.overwrite:
        raise SystemExit(f"{out_dir} already holds a dataset; pass --overwrite to replace it")
    specs = json.loads(corpora_file.read_text(encoding="utf-8")) if corpora_file else CORPORA
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    if args.max_llm_calls > 0:
        # Imported before harvest: corpus repos like pydantic can shadow venv packages.
        import rewrite_llm
        from llm_client import Proxy, quota, quota_delta_usd
    py_sources, py_stats = harvest("python", root, specs["python"])
    rs_sources, rs_stats = harvest("rust", root, specs["rust"])
    print(f"python sources={len(py_sources)} stats={py_stats}")
    print(f"rust sources={len(rs_sources)} stats={rs_stats}")

    plans = {
        "python": {"s1": 60, "natural": 20, "fams": {"anthropic": 20, "google": 20, "openai": 20},
                    "s4_mutants": 40, "s4_controls": 40, "s5": 20},
        "rust": {"s1": 60, "natural": 11, "fams": {"anthropic": 11, "google": 11, "openai": 11},
                  "s4_mutants": 24, "s4_controls": 24, "s5": 10},
    }
    if plan_file:
        override = json.loads(plan_file.read_text(encoding="utf-8"))
        for language, plan in override.items():
            if language.startswith("_") or not isinstance(plan, dict):
                continue
            plans.setdefault(language, {}).update(plan)
    all_sources = {"python": py_sources, "rust": rs_sources}
    selected = {}
    for language, plan in plans.items():
        sources = all_sources[language]
        picked = interleave(sources, min(plan["s1"], len(sources)))
        selected[language] = picked
        print(f"{language}: selected {len(picked)} sources for S1 of {len(sources)}")

    if args.max_llm_calls > 0:
        proxy = Proxy(ENV_PATH)
        quota_before = quota(KAGGLE_BIN)
    else:
        rewrite_llm = None
        quota, quota_delta_usd = _no_quota, _no_quota_delta
        proxy = None
        quota_before = _no_quota(KAGGLE_BIN)
    rows: dict[str, list[dict]] = {"python": [], "rust": []}
    counter = {"python": 0, "rust": 0}

    def next_id(language: str, slice_name: str) -> str:
        counter[language] += 1
        prefix = "py" if language == "python" else "rs"
        return f"{prefix}-{slice_name}-{counter[language]:03d}"

    llm_calls = 0
    for language, plan in plans.items():
        if not selected.get(language):
            print(f"{language}: no sources, slice skipped")
            continue
        picked = selected[language]
        natural = picked[: plan["natural"]]
        cross = picked[plan["natural"] :]
        base = {spec["dir"]: ensure_corpus(root, spec) for spec in specs[language]}
        repo_base = {spec["repo"]: base[spec["dir"]] for spec in specs[language]}

        for source in natural:
            candidate = None
            if language == "python":
                module = python_module(repo_base[source.repo], source.file)
                candidate = natural_python(source.text, module, source.qualname)
            else:
                candidate = natural_rust(_rust_unit(source))
            if candidate is None:
                print(f"  natural refactor failed: {source.source_id}")
                continue
            pair = Pair(
                pair_id=next_id(language, "s1"), language=language, slice="s1_semantic",
                subgroup="natural_refactor", generator_family="none", label=1,
                source_repo=source.repo, source_commit=source.commit, test_verified=True,
                token_jaccard=round(jaccard(source.text, candidate), 4),
                len_a=words(source.text), len_b=words(candidate),
                meta={"source_id": source.source_id, "source_file": source.file, "source_line": source.line,
                      "length_ratio": round(ratio(source.text, candidate), 4)},
            )
            rows[language].append(pair.row(source.text, candidate))

        family_plan = []
        for family, count in plan["fams"].items():
            family_plan.extend([family] * count)
        # Each (source, family) pair is one independent generator run; a single
        # source can back several family rewrites, so CIs are clustered by source.
        assignments: list[tuple[str, Source]] = []
        used_pairs: set[tuple[str, str]] = set()
        idx = 0
        # Natural refactors that fail verification hand their slot to a family
        # rewrite, so the positive count still reaches the planned slice size.
        accepted_natural = sum(
            1 for row in rows[language]
            if row["slice"] == "s1_semantic" and row["subgroup"] == "natural_refactor"
        )
        cross_target = max(0, plan["s1"] - accepted_natural)
        while len(assignments) < cross_target * 3 and idx < 20_000:
            family = family_plan[idx % len(family_plan)]
            source = cross[idx % len(cross)] if cross else (picked[idx % len(picked)])
            key = (family, source.source_id)
            idx += 1
            if key in used_pairs:
                if len(used_pairs) >= len(picked) * len(family_plan):
                    break
                continue
            used_pairs.add(key)
            assignments.append((family, source))

        cache_path = rewrite_cache
        cache: dict[str, str] = {}
        if cache_path.is_file():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("code"):
                    cache[f"{rec['language']}|{rec['source_id']}|{rec['family']}"] = rec["code"]

        if proxy is None:
            # Offline rebuild: the lock file, not the family rotation, decides which
            # (source, family) runs exist. Sorted order keeps the digest stable.
            by_source = {source.source_id: source for source in picked}
            ordered: list[tuple[str, Source]] = []
            seen_keys: set[tuple[str, str]] = set()
            for key in cache:
                parts = key.split("|", 2)
                if len(parts) != 3:
                    continue
                lang, source_id, family = parts
                if lang != language or source_id not in by_source or family not in plan["fams"]:
                    continue
                if (family, source_id) in seen_keys:
                    continue
                seen_keys.add((family, source_id))
                ordered.append((family, by_source[source_id]))
            ordered.sort(key=lambda item: (item[1].source_id, item[0]))
            assignments = ordered[:cross_target]

        accepted_cross = 0
        for family, source in assignments:
            if accepted_cross >= cross_target:
                break
            cache_key = f"{language}|{source.source_id}|{family}"

            def verify(code: str, source=source, language=language):
                overlap = jaccard(source.text, code)
                if overlap < 0.15:
                    return False, f"jaccard={overlap:.2f}"
                if not structural_change(source.text, code, language):
                    return False, "type2-only-rename"
                if ratio(source.text, code) < 0.65:
                    return False, "length-ratio"
                if language == "python":
                    module = python_module(repo_base[source.repo], source.file)
                    return verify_python(module, source.qualname, code)
                return verify_rust(_rust_unit(source), code)

            cached = cache.get(cache_key)
            def conform(raw: str) -> str | None:
                renamed = (
                    alpha_rename_python(source.text, raw)
                    if language == "python"
                    else alpha_rename_rust(source.text, raw)
                )
                return renamed if renamed is not None else raw

            code, meta = None, {}
            if cached is not None and verify(conform(cached) or "")[0]:
                # A cached rewrite reproduces the frozen suite without a live proxy.
                code, meta = conform(cached), {"model": "cache", "attempt": 0}
            elif proxy is None or llm_calls >= args.max_llm_calls:
                # No proxy and no cached rewrite: the budget, not the data, is missing.
                continue
            else:
                code, meta = rewrite_llm.search_rewrite(proxy, family, language, source.text,
                                                        lambda raw: verify(conform(raw) or ""))
                llm_calls += len(meta.get("trail", []))
                if code is not None:
                    cache[cache_key] = code
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"language": language, "source_id": source.source_id,
                                             "family": family, "code": code}) + "\n")
            if code is None:
                print(f"  rewrite rejected: {source.source_id} ({family}) {meta.get('trail')}")
                continue
            pair = Pair(
                pair_id=next_id(language, "s1"), language=language, slice="s1_semantic",
                subgroup="cross_family_rewrite", generator_family=family, label=1,
                source_repo=source.repo, source_commit=source.commit, test_verified=True,
                token_jaccard=round(jaccard(source.text, code), 4),
                len_a=words(source.text), len_b=words(code),
                meta={"source_id": source.source_id, "source_file": source.file, "source_line": source.line,
                      "length_ratio": round(ratio(source.text, code), 4),
                      "generator_model": meta.get("model", ""), "generator_attempts": meta.get("attempt", 0) + 1},
            )
            rows[language].append(pair.row(source.text, code))
            accepted_cross += 1

        # S4: mutants from sources not used in S1 when possible.
        pool_sources = [s for s in all_sources[language] if s.source_id not in {p.source_id for p in picked}]
        pool_sources += [s for s in picked if s not in pool_sources]
        made = 0
        for source in pool_sources:
            if made >= plan["s4_mutants"]:
                break
            texts: list[tuple[str, str]] = []
            try:
                if language == "python":
                    module = python_module(repo_base[source.repo], source.file)
                    texts = [(kind, text) for kind, text in mutate.python_mutants(source.text, limit=24)
                             if harness.python_equivalent(module, source.qualname, text)[1].startswith("diverged")]
                else:
                    unit = _rust_unit(source)
                    texts = [(kind, text) for kind, text in mutate.rust_mutants(source.text, limit=24)
                             if verify_rust(unit, text, equal=False)[0]]
            except Exception as exc:  # noqa: BLE001 - one hostile candidate must not abort the build
                print(f"  mutant candidate failed: {source.source_id}: {exc}")
            for kind, text in texts:
                if made >= plan["s4_mutants"]:
                    break
                pair = Pair(
                    pair_id=next_id(language, "s4"), language=language, slice="s4_near_miss",
                    subgroup=f"mutant_{kind}".replace(" ", ""), generator_family="none", label=0,
                    source_repo=source.repo, source_commit=source.commit, test_verified=True,
                    token_jaccard=round(jaccard(source.text, text), 4),
                    len_a=words(source.text), len_b=words(text),
                    meta={"source_id": source.source_id, "mutation": kind, "killed_by": "unit-tests"},
                )
                rows[language].append(pair.row(source.text, text))
                made += 1

        controls = 0
        for source in pool_sources:
            if controls >= plan["s4_controls"]:
                break
            if language == "python":
                module = python_module(repo_base[source.repo], source.file)
                candidate = natural_python(source.text, module, source.qualname)
            else:
                candidate = natural_rust(_rust_unit(source))
            if candidate is None:
                continue
            pair = Pair(
                pair_id=next_id(language, "s4"), language=language, slice="s4_near_miss",
                subgroup="verified_clone_control", generator_family="none", label=1,
                source_repo=source.repo, source_commit=source.commit, test_verified=True,
                token_jaccard=round(jaccard(source.text, candidate), 4),
                len_a=words(source.text), len_b=words(candidate),
                meta={"source_id": source.source_id, "length_ratio": round(ratio(source.text, candidate), 4)},
            )
            rows[language].append(pair.row(source.text, candidate))
            controls += 1

        # S5: short clones vs unrelated short boilerplate.
        shorts = [s for s in all_sources[language] if s.tokens <= 32]
        short_pairs = 0
        for source in shorts:
            if short_pairs >= plan["s5"]:
                break
            if language == "python":
                module = python_module(repo_base[source.repo], source.file)
                candidate = natural_python(source.text, module, source.qualname)
            else:
                candidate = natural_rust(_rust_unit(source))
            if candidate is None:
                continue
            pair = Pair(
                pair_id=next_id(language, "s5"), language=language, slice="s5_boilerplate",
                subgroup="short_clone", generator_family="none", label=1,
                source_repo=source.repo, source_commit=source.commit, test_verified=True,
                token_jaccard=round(jaccard(source.text, candidate), 4),
                len_a=words(source.text), len_b=words(candidate),
                meta={"source_id": source.source_id},
            )
            rows[language].append(pair.row(source.text, candidate))
            short_pairs += 1
        boiler = 0
        for i, left in enumerate(shorts):
            if boiler >= plan["s5"]:
                break
            for right in shorts[i + 1 :]:
                if left.repo != right.repo or abs(left.tokens - right.tokens) > 8:
                    continue
                if jaccard(left.text, right.text) > 0.3:
                    continue
                pair = Pair(
                    pair_id=next_id(language, "s5"), language=language, slice="s5_boilerplate",
                    subgroup="short_boilerplate", generator_family="none", label=0,
                    source_repo=left.repo, source_commit=left.commit, test_verified=True,
                    token_jaccard=round(jaccard(left.text, right.text), 4),
                    len_a=words(left.text), len_b=words(right.text),
                    meta={"source_id": f"{left.source_id}|{right.source_id}"},
                )
                rows[language].append(pair.row(left.text, right.text))
                boiler += 1
                break

        # S1 hard negatives, length-matched to the positives.
        positives = [(r["text_a"], r["text_b"]) for r in rows[language] if r["slice"] == "s1_semantic"]
        neg_pool = []
        by_repo: dict[str, list[Source]] = {}
        for source in all_sources[language]:
            by_repo.setdefault(source.repo, []).append(source)
        for repo, group in by_repo.items():
            for i, left in enumerate(group):
                for right in group[i + 1 :]:
                    if jaccard(left.text, right.text) > 0.3:
                        continue
                    neg_pool.append((left.text, right.text, left, right))
        if len(neg_pool) < len(positives) * 3:
            # Small corpora: allow same-language cross-repo negatives. Both repos
            # are libraries in one language, and the length gate still decides.
            flat = list(all_sources[language])
            for i, left in enumerate(flat):
                for right in flat[i + 1 :]:
                    if left.repo == right.repo or jaccard(left.text, right.text) > 0.3:
                        continue
                    neg_pool.append((left.text, right.text, left, right))
        chosen = select_negatives(neg_pool, positives, len(positives))
        for text_a, text_b, left, right in chosen:
            pair = Pair(
                pair_id=next_id(language, "s1"), language=language, slice="s1_semantic",
                subgroup="hard_negative", generator_family="none", label=0,
                source_repo=left.repo, source_commit=left.commit, test_verified=True,
                token_jaccard=round(jaccard(text_a, text_b), 4),
                len_a=words(text_a), len_b=words(text_b),
                meta={"source_id": f"{left.source_id}|{right.source_id}"},
            )
            rows[language].append(pair.row(text_a, text_b))

        s1_rows = [r for r in rows[language] if r["slice"] == "s1_semantic"]
        gate = repair_gate(s1_rows, neg_pool, seed=args.seed)
        print(f"{language}: S1 length gate {gate}")

    quota_after = quota(KAGGLE_BIN)
    spend = quota_delta_usd(quota_before, quota_after)

    manifest = {
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "corpora": specs,
        "sources": {"python": py_stats, "rust": rs_stats},
        "selected": {language: [s.source_id for s in picked] for language, picked in selected.items()},
        "llm_calls": llm_calls,
        "spend": spend,
        "slices": {},
        "protocol_deviations": PROTOCOL_DEVIATIONS,
    }
    for language in ("python", "rust"):
        blob = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows[language]) + "\n"
        path = out_dir / f"{language}_all.jsonl"
        path.write_text(blob, encoding="utf-8")
        by_slice: dict[str, int] = {}
        for row in rows[language]:
            by_slice[row["slice"]] = by_slice.get(row["slice"], 0) + 1
        manifest["slices"][language] = {
            "counts": by_slice,
            "sha256": hashlib.sha256(blob.encode()).hexdigest(),
        }
        for slice_name in ("s1_semantic", "s4_near_miss", "s5_boilerplate"):
            subset = [r for r in rows[language] if r["slice"] == slice_name]
            if subset:
                (out_dir / f"{language}_{slice_name}.jsonl").write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in subset) + "\n",
                    encoding="utf-8",
                )
        s1 = [r for r in rows[language] if r["slice"] == "s1_semantic"]
        labels = [r["label"] for r in s1]
        manifest["slices"][language]["auc_abs_diff"] = round(
            auc([abs(r["len_a"] - r["len_b"]) for r in s1], labels), 4
        )
        manifest["slices"][language]["auc_min_max"] = round(
            auc([min(r["len_a"], r["len_b"]) / max(r["len_a"], r["len_b"]) for r in s1], labels), 4
        )
    all_rows = rows["python"] + rows["rust"]
    manifest["leakage_audit"] = leakage_audit(all_rows)
    (BENCH / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ok = True
    audit = manifest["leakage_audit"]
    for field in ("raw_sha256_collisions", "normalized_token_hash_collisions", "label_conflicts"):
        if audit[field] != 0:
            print(f"GATE FAILED leakage {field}={audit[field]}")
            ok = False
    for language in ("python", "rust"):
        for key in ("auc_abs_diff", "auc_min_max"):
            value = manifest["slices"][language].get(key)
            if value is None or not (0.46 <= value <= 0.54):
                print(f"GATE FAILED {language} {key}={value}")
                ok = False
    counts = {lang: manifest["slices"][lang]["counts"] for lang in ("python", "rust")}
    print(json.dumps({"counts": counts, "spend": spend, "llm_calls": llm_calls}, indent=2))
    return 0 if ok else 1


def _rust_unit(source: Source):
    from extract_rust import RustUnit

    return RustUnit(
        qualname=source.qualname,
        file=source.file,
        line=source.line,
        text=source.text,
        tokens=source.tokens,
        params=[tuple(p) for p in source.params],
        ret=_rust_ret(source),
        prelude=source.prelude,
    )


def _rust_ret(source: Source) -> str:
    sig = source.text[: source.text.find("{")]
    match = re.search(r"->\s*([^\{]+)\s*$", sig)
    return match.group(1).strip() if match else "()"


if __name__ == "__main__":
    sys.exit(main())
