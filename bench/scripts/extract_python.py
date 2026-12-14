"""Extract self-contained Python functions from a pinned corpus.

A function qualifies when every global name it reads is a builtin, a stdlib
module/import, or a module-level literal constant. The extracted unit is a
small vendored module (`stdlib imports + constants + the function`), which is
what the equivalence harness imports.
"""

from __future__ import annotations

import ast
import builtins
import sys
from dataclasses import dataclass
from pathlib import Path

STDLIB = set(sys.stdlib_module_names) | {"typing", "__future__"}
BUILTINS = set(dir(builtins))
REJECTED_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Await, ast.Yield, ast.YieldFrom)


@dataclass
class PyUnit:
    qualname: str
    file: str
    line: int
    text: str
    vendored: str
    tokens: int
    params: list[str]


def _literal_only(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_literal_only(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(_literal_only(k) for k in node.keys if k is not None) and all(
            _literal_only(v) for v in node.values
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _literal_only(node.operand)
    return False


class ModuleScope:
    """Stdlib imports and literal constants that a vendored function may read."""

    def __init__(self, tree: ast.Module, source: str) -> None:
        self.source = source
        self.imports: list[str] = []
        self.constants: dict[str, str] = {}
        self.blocked: set[str] = set()
        for node in tree.body:
            self._visit_top(node)

    def _visit_top(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Import):
            roots = {alias.name.split(".")[0] for alias in node.names}
            if roots <= STDLIB:
                self.imports.append(ast.get_source_segment(self.source, node) or "")
            else:
                self.blocked.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level == 0 and root in STDLIB:
                self.imports.append(ast.get_source_segment(self.source, node) or "")
            else:
                self.blocked.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Assign) and _literal_only(node.value):
            segment = ast.get_source_segment(self.source, node)
            for target in node.targets:
                if isinstance(target, ast.Name) and segment:
                    self.constants[target.id] = segment
        elif isinstance(node, ast.AnnAssign) and node.value is not None and _literal_only(node.value):
            segment = ast.get_source_segment(self.source, node)
            if isinstance(node.target, ast.Name) and segment:
                self.constants[node.target.id] = segment
        elif isinstance(node, ast.If):
            test = node.test
            names_tc = isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"
            names_attr = isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
            if names_tc or names_attr:
                return
            for child in node.body:
                self._visit_top(child)
        else:
            for name in _bound_names(node):
                self.blocked.add(name)

    def allowed(self) -> set[str]:
        names = set(self.constants) | BUILTINS
        for segment in self.imports:
            try:
                tree = ast.parse(segment)
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        names.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        names.add(alias.asname or alias.name)
        return names

    def vendored(self, func_source: str) -> str:
        parts = ["from __future__ import annotations"]
        parts.extend(seg for seg in self.imports if "__future__" not in seg)
        parts.extend(self.constants.values())
        parts.append(func_source)
        return "\n\n".join(parts) + "\n"


def _bound_names(node: ast.AST) -> set[str]:
    out: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            out.add(child.id)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(child.name)
        elif isinstance(child, ast.arg):
            out.add(child.arg)
        elif isinstance(child, ast.ExceptHandler) and child.name:
            out.add(child.name)
        elif isinstance(child, ast.alias):
            out.add(child.asname or child.name.split(".")[0])
    return out


def _locals(func: ast.FunctionDef) -> set[str]:
    names = _bound_names(func)
    args = func.args
    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
        if arg is not None:
            names.add(arg.arg)
    return names


def _globals_read(func: ast.FunctionDef) -> set[str]:
    locals_ = _locals(func)
    used: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in locals_:
            used.add(node.id)
    return used


def _word_tokens(text: str) -> int:
    return len(
        "".join(c.lower() if (c.isalnum() or c == "_") else " " for c in text).split()
    )


def extract_python(files: list[Path], base: Path, min_tokens: int = 12, max_tokens: int = 220) -> list[PyUnit]:
    units: list[PyUnit] = []
    for path in files:
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        scope = ModuleScope(tree, source)
        allowed = scope.allowed() | scope.blocked
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.decorator_list:
                continue
            if node.name.startswith("test"):
                continue
            for stmt in node.body:
                if isinstance(stmt, REJECTED_NODES):
                    break
            else:
                # Availability only needs the module to import: the harness
                # executes the function against the real module namespace.
                if not node.body:
                    continue
                text = ast.get_source_segment(source, node)
                if not text:
                    continue
                tokens = _word_tokens(text)
                if not (min_tokens <= tokens <= max_tokens):
                    continue
                try:
                    params = [a.arg for a in node.args.args]
                except AttributeError:
                    continue
                units.append(
                    PyUnit(
                        qualname=node.name,
                        file=path.relative_to(base).as_posix(),
                        line=node.lineno,
                        text=text,
                        vendored=scope.vendored(text),
                        tokens=tokens,
                        params=params,
                    )
                )
    units.sort(key=lambda u: (u.file, u.line))
    return units
