"""Deterministic single-site AST veto shared by the hybrid and audit arms.

The veto answers one question only: do the two snippets differ by exactly one
behaviour-changing site of the kind the S4 mutant generator produces (operator
swap, literal bump, negation flip)? A positive veto overrides the bi-encoder to
`distinct`, which is the only signal the judge cannot learn from a 6-layer
encoder at 512 tokens.

Design notes:
- Pure standard library. The LLM client is never imported here, so the veto
  runs on a machine without `openai` installed.
- Structural punctuation (brackets, commas, dots) is dropped before the diff.
  `ast.unparse` keeps the parentheses a BoolOp needs, and a mutant that wraps a
  comparison in a guard can add or drop a bracket pair; punctuation must not
  count as a change.
- Rust snippets have no structural parser available, so identifiers are
  alpha-normalised against the original before the diff. Without it, an
  alpha-renamed clone control plus one mutant site reads as many changes and the
  veto silently misses it.
"""

from __future__ import annotations

import difflib
import re

TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+|==|!=|<=|>=|&&|\|\||<<|>>|//|\*\*|->|=>|[^\s]"
)

# Brackets, separators and member access: never behaviour on their own.
STRUCTURAL = set("()[]{},;:.")

OPS = {
    "==", "!=", "<", "<=", ">", ">=",
    "&&", "||", "and", "or", "is", "in",
    "+", "-", "*", "/", "//", "**", "%",
    "&", "|", "^", "~", "<<", ">>",
}

NEGATORS = {"not", "!"}

# One BoolOp AST site can flip several identical connectors at once (`a and b
# and c` -> `a or b or c`). A diff of that shape is still a single-site mutant.
UNIFORM_SWAPS = {("and", "or"), ("or", "and"), ("&&", "||"), ("||", "&&")}

RS_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
RS_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

RS_KEYWORDS = {
    "as", "async", "await", "break", "const", "continue", "dyn", "else", "enum",
    "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match",
    "mod", "move", "mut", "pub", "ref", "return", "self", "Self", "static",
    "struct", "super", "trait", "true", "type", "unsafe", "use", "where",
    "while", "crate",
}


def canonicalize_python(text: str) -> str:
    """Normalise Python formatting so the diff shows operator/literal edits only."""
    import ast

    try:
        return ast.unparse(ast.parse(text))
    except (SyntaxError, ValueError):
        return text


def rust_shape(text: str) -> str:
    """Alias every non-keyword identifier by first appearance.

    Both sides of a pair get the same treatment, so a pure rename collapses and a
    one-site operator edit stays visible. Renames that also reorder bindings may
    hide a mutant, which is the safe direction: no false veto.
    """
    text = RS_COMMENT_RE.sub(" ", text)
    mapping: dict[str, str] = {}

    def alias(match: re.Match[str]) -> str:
        name = match.group(0)
        if name in RS_KEYWORDS:
            return name
        if name not in mapping:
            mapping[name] = f"v{len(mapping)}"
        return mapping[name]

    return RS_NAME_RE.sub(alias, text)


def semantic_tokens(text: str, language: str) -> list[str]:
    """Tokens that can change behaviour: identifiers, literals, operators."""
    if language == "python":
        text = canonicalize_python(text)
    elif language == "rust":
        text = rust_shape(text)
    return [tok for tok in TOKEN_RE.findall(text) if tok not in STRUCTURAL]


def _is_number(tok: str) -> bool:
    return tok[:1].isdigit()


def single_site_veto(text_a: str, text_b: str, language: str = "python") -> bool:
    """True when the pair differs by exactly one operator, negation or literal."""
    left = semantic_tokens(text_a, language)
    right = semantic_tokens(text_b, language)
    changes = [
        op for op in difflib.SequenceMatcher(a=left, b=right, autojunk=False).get_opcodes()
        if op[0] != "equal"
    ]
    if not changes:
        return False
    if len(changes) > 1:
        return _uniform_connector_swap(left, right, changes)
    tag, i1, i2, j1, j2 = changes[0]
    if tag == "replace":
        return _replace_is_single_site(left[i1:i2], right[j1:j2])
    if tag == "insert":
        return j2 - j1 == 1 and right[j1] in NEGATORS
    if tag == "delete":
        return i2 - i1 == 1 and left[i1] in NEGATORS
    return False


def _uniform_connector_swap(left: list[str], right: list[str], changes: list[tuple]) -> bool:
    pairs = set()
    for _tag, i1, i2, j1, j2 in changes:
        if (i2 - i1) != 1 or (j2 - j1) != 1:
            return False
        pairs.add((left[i1], right[j1]))
    return len(pairs) == 1 and pairs.pop() in UNIFORM_SWAPS


def _replace_is_single_site(left: list[str], right: list[str]) -> bool:
    if len(left) == 1 and len(right) == 1:
        a, b = left[0], right[0]
        if a in OPS and b in OPS:
            return True
        return _is_number(a) and _is_number(b)
    # `is` -> `is not` can align as a 1-token replace of 2 tokens.
    if len(right) - len(left) == 1 and right[-1] in NEGATORS:
        return left == right[:-1]
    if len(left) - len(right) == 1 and left[-1] in NEGATORS:
        return left[:-1] == right
    return False
