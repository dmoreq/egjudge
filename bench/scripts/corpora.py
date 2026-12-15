"""Pinned corpora metadata for the Track A benchmark suite.

Every corpus is a public MIT/Apache-2.0 repository checked out at an exact
commit. The database extractor never reads from `engram-judge` training data,
so a pair built here cannot leak a training example by construction; the hash
audit in `build_datasets.py` additionally proves zero raw/normalised overlap
with the repository's own evaluation corpora.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

CORPORA = {
    "python": [
        {
            "repo": "python-attrs/cattrs",
            "url": "https://github.com/python-attrs/cattrs.git",
            "commit": "150d96fa9ed27bafd5e7be744e236e6e1efc214d",
            "license": "MIT",
            "dir": "cattrs",
            "roots": ["src/cattrs"],
        },
        {
            "repo": "psf/requests",
            "url": "https://github.com/psf/requests.git",
            "commit": "76dfda3dbbe33933fa68700320ad889a3b97aa6a",
            "license": "Apache-2.0",
            "dir": "requests",
            "roots": ["requests", "src/requests"],
        },
    ],
    "rust": [
        {
            "repo": "clap-rs/clap",
            "url": "https://github.com/clap-rs/clap.git",
            "commit": "275db34ea9ac56b0f07bba784ab77a535bb492cc",
            "license": "MIT OR Apache-2.0",
            "dir": "clap",
            "roots": ["clap_builder/src", "clap_lex/src", "clap_derive/src"],
        },
        {
            "repo": "BurntSushi/ripgrep",
            "url": "https://github.com/BurntSushi/ripgrep.git",
            "commit": "3e85c6c148fdce38a99ceeb9d2780dc7b03b4a4f",
            "license": "MIT OR Unlicense",
            "dir": "ripgrep",
            "roots": ["crates/core", "crates/globset/src", "crates/grep/src", "crates/searcher/src"],
        },
    ],
}


def corpus_root_default() -> Path:
    return Path(__file__).resolve().parents[1] / ".corpus"


def ensure_corpus(root: Path, spec: dict, allow_network: bool = True) -> Path:
    """Check out one pinned corpus, fetching it when missing and allowed."""
    target = root / spec["dir"]
    if (target / ".git").is_dir():
        head = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if head and head != spec["commit"]:
            raise SystemExit(f"{target}: HEAD {head[:8]} != pinned {spec['commit'][:8]}")
        return target
    if not allow_network:
        raise SystemExit(f"{target}: missing pinned corpus and --offline was set")
    target.mkdir(parents=True, exist_ok=True)
    # `subprocess` below already prefixes `git -C <dir>`, so argv holds subcommands only.
    for cmd in (
        ["init", "-q"],
        ["remote", "add", "origin", spec["url"]],
        ["fetch", "-q", "--depth", "1", "origin", spec["commit"]],
        ["checkout", "-q", "FETCH_HEAD"],
    ):
        subprocess.run(["git", "-C", str(target), *cmd], check=True)
    return target


def source_files(base: Path, spec: dict, suffix: str) -> list[Path]:
    files: list[Path] = []
    for rel in spec["roots"]:
        root = base / rel
        if root.is_dir():
            files.extend(sorted(root.rglob(f"*{suffix}")))
    if not files:
        files = sorted(base.rglob(f"*{suffix}"))
    # `__main__.py` runs its CLI on import, and `_test.rs` files pull in harness
    # crates a single-unit compile cannot resolve.
    return [
        p for p in files
        if "/tests/" not in p.as_posix()
        and not p.name.endswith("_test.rs")
        and p.name != "__main__.py"
    ]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_tokens(text: str) -> list[str]:
    return "".join(
        c.lower() if (c.isalnum() or c == "_") else " " for c in text
    ).split()


PY_KEYWORDS = {
    "def", "return", "if", "elif", "else", "for", "while", "in", "not", "and", "or",
    "is", "none", "true", "false", "self", "cls", "import", "from", "as", "with", "try",
    "except", "finally", "raise", "yield", "lambda", "pass", "break", "continue", "class",
    "global", "nonlocal", "assert", "del", "async", "await", "match", "case",
}
RS_KEYWORDS = {
    "fn", "let", "mut", "if", "else", "match", "for", "while", "loop", "in", "return",
    "self", "super", "crate", "use", "mod", "pub", "struct", "enum", "impl", "trait",
    "where", "as", "ref", "move", "async", "await", "unsafe", "const", "static", "type",
    "true", "false", "break", "continue", "dyn", "extern", "Some", "None", "Ok", "Err",
}
STOPWORDS = PY_KEYWORDS | RS_KEYWORDS | {
    "str", "int", "bool", "usize", "u8", "u16", "u32", "u64", "i32", "i64", "char",
    "string", "vec", "option", "result", "len", "new", "from", "to", "of", "a", "b",
}


def code_jaccard(left: str, right: str) -> float:
    """Jaccard over identifier tokens with language keywords removed.

    Raw token Jaccard is dominated by shared keywords (`def`, `return`, `if`), so
    it cannot separate a genuine Type-3 rewrite from a copy. Dropping keywords and
    single-character names measures identifier reuse instead.
    """
    def idents(text: str) -> set[str]:
        toks = {
            tok
            for tok in "".join(c.lower() if (c.isalnum() or c == "_") else " " for c in text).split()
            if len(tok) > 1 and tok not in STOPWORDS and not tok.isdigit()
        }
        return toks

    a, b = idents(left), idents(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def alpha_rename_python(original: str, candidate: str) -> str | None:
    """Rename every candidate identifier that matches an original local/parameter."""
    import ast

    try:
        tree = ast.parse(original)
    except SyntaxError:
        return None
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None:
        return None
    local_names = {a.arg for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local_names.add(node.id)
    if not local_names:
        return None
    mapping = {name: f"{name}_r{i}" for i, name in enumerate(sorted(local_names)) if len(name) > 1}
    try:
        cand = ast.parse(candidate)
    except SyntaxError:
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

    out = Renamer().visit(cand)
    ast.fix_missing_locations(out)
    return ast.unparse(out)


def alpha_rename_rust(original: str, candidate: str) -> str:
    """Prefix-rename parameters and `let` bindings shared with the original."""
    import re

    names = {m.group(1) for m in re.finditer(r"\blet\s+(?:mut\s+)?(\w+)", original)}
    head = original[: original.find("{")]
    inside = re.search(r"\(([^)]*)\)", head)
    if inside:
        for part in inside.group(1).split(","):
            name = part.partition(":")[0].strip().removeprefix("mut ").strip()
            if name:
                names.add(name)
    out = candidate
    for name in sorted(names):
        if len(name) <= 1:
            continue
        out = re.sub(rf"\b{re.escape(name)}\b", f"r_{name}", out)
    return out


def structural_change(original: str, candidate: str, language: str) -> bool:
    """True when the candidate is more than an identifier-consistent rename.

    Every identifier is replaced by `I`, then the normalised token/AST shape is
    compared. Equal shapes mean a pure Type-2 rename, which the S1 gate rejects.
    """
    import ast
    import re

    if language == "python":
        def shape(text: str) -> str:
            try:
                tree = ast.parse(text)
            except SyntaxError:
                return ""

            class Anon(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.AST:
                    node.id = "I"
                    return node

                def visit_arg(self, node: ast.arg) -> ast.AST:
                    node.arg = "I"
                    return node

                def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
                    self.generic_visit(node)
                    node.attr = "I"
                    return node

                def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
                    node.name = "I"
                    return self.generic_visit(node)

                def visit_Constant(self, node: ast.Constant) -> ast.AST:
                    if isinstance(node.value, str):
                        node.value = "S"
                    return node

            return ast.dump(Anon().visit(tree))

        return shape(original) != shape(candidate)

    keywords = RS_KEYWORDS if "RS_KEYWORDS" in globals() else set()
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", candidate)
    original_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", original)
    def normalize(items: list[str]) -> list[str]:
        out = []
        for item in items:
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", item) and item not in keywords:
                out.append("I")
            elif item.isdigit():
                out.append("N")
            elif len(item) == 1 and not item.isalnum():
                out.append(item)
            else:
                out.append(item)
        return out
    return normalize(original_tokens) != normalize(tokens)
