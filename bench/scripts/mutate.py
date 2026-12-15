"""Deterministic single-site mutants for the S4 near-miss slice.

A mutant is kept only when the executable harness diverges from the pristine
source: that divergence is the proof that the mutant fails a real per-function
unit test while the pristine source passes it.
"""

from __future__ import annotations

import ast
import re

PY_COMPARE_SWAPS = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}
PY_BINOP_SWAPS = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}
PY_BOOLOP_SWAPS = {ast.And: ast.Or, ast.Or: ast.And}


def _dfs(node: ast.AST):
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _dfs(child)


def _classify(node: ast.AST) -> str | None:
    if isinstance(node, ast.Compare) and type(node.ops[0]) in PY_COMPARE_SWAPS:
        return "compare"
    if isinstance(node, ast.BinOp) and type(node.op) in PY_BINOP_SWAPS:
        return "binop"
    if isinstance(node, ast.BoolOp) and type(node.op) in PY_BOOLOP_SWAPS:
        return "boolop"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "not"
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return "int"
    if isinstance(node, ast.If) and not node.orelse:
        return "if"
    return None


def _apply(node: ast.AST, kind: str) -> ast.AST | None:
    if kind == "compare" and isinstance(node, ast.Compare):
        node.ops[0] = PY_COMPARE_SWAPS[type(node.ops[0])]()
        return node
    if kind == "binop" and isinstance(node, ast.BinOp):
        node.op = PY_BINOP_SWAPS[type(node.op)]()
        return node
    if kind == "boolop" and isinstance(node, ast.BoolOp):
        node.op = PY_BOOLOP_SWAPS[type(node.op)]()
        return node
    if kind == "not" and isinstance(node, ast.UnaryOp):
        return node.operand
    if kind == "int" and isinstance(node, ast.Constant):
        node.value = int(node.value) + 1
        return node
    if kind == "if" and isinstance(node, ast.If):
        node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
        return node
    return None


class _Replace(ast.NodeTransformer):
    """Replace exactly one node object identity with a prepared substitute."""

    def __init__(self, target: ast.AST, replacement: ast.AST) -> None:
        self.target = target
        self.replacement = replacement

    def visit(self, node: ast.AST) -> ast.AST:
        if node is self.target:
            return self.replacement
        return super().visit(node)


def python_mutants(source: str, limit: int = 24) -> list[tuple[str, str]]:
    """Return `(site_kind, mutated_source)` pairs, one DFS site per mutant."""
    try:
        base = ast.parse(source)
    except SyntaxError:
        return []
    sites: list[tuple[str, int]] = []
    for idx, node in enumerate(_dfs(base)):
        kind = _classify(node)
        if kind is not None:
            sites.append((kind, idx))
    out: list[tuple[str, str]] = []
    for kind, idx in sites:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            break
        target = None
        for node_idx, node in enumerate(_dfs(tree)):
            if node_idx == idx:
                target = node
                break
        if target is None:
            continue
        replacement = _apply(target, kind)
        if replacement is None:
            continue
        if replacement is target:
            mutated = tree
        else:
            mutated = _Replace(target, replacement).visit(tree)
        ast.fix_missing_locations(mutated)
        try:
            text = ast.unparse(mutated)
        except (ValueError, AttributeError):
            continue
        if text != source:
            out.append((kind, text))
        if len(out) >= limit:
            break
    return out


RS_SWAPS = {
    "==": "!=",
    "!=": "==",
    "<=": "<",
    "<": "<=",
    ">=": ">",
    ">": ">=",
    "&&": "||",
    "||": "&&",
    "+": "-",
    "-": "+",
    "*": "/",
    "/": "*",
}
RS_SPLIT = re.compile(r"(\s+|==|!=|<=|>=|&&|\|\||[<>+\-*/])")
RS_LITERAL = re.compile(r"(?<![\w.])(\d+)(?![\w.])")


def rust_mutants(source: str, limit: int = 8) -> list[tuple[str, str]]:
    """Return `(site_kind, mutated_source)` pairs, one operator or literal per site."""
    parts = RS_SPLIT.split(source)
    out: list[tuple[str, str]] = []
    for pos, part in enumerate(parts):
        replacement = RS_SWAPS.get(part)
        if replacement is None:
            continue
        mutated = "".join(parts[:pos] + [replacement] + parts[pos + 1 :])
        if mutated != source:
            out.append((f"op:{part}->{replacement}", mutated))
        if len(out) >= limit:
            return out
    for match in RS_LITERAL.finditer(source):
        value = int(match.group(1))
        mutated = source[: match.start(1)] + str(value + 1) + source[match.end(1) :]
        if mutated != source:
            out.append(("const+1", mutated))
            break
    return out[:limit]
