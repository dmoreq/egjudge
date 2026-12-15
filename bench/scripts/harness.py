"""Executable equivalence harnesses for extracted single-function sources.

Python: import the function from a vendored module (stdlib imports plus literal
constants only) and compare pristine vs candidate outputs on five inputs.
Rust: compile `rustc --edition 2021 --test` with both functions and
`assert_eq!` on five primitive argument lists.

A pair is `verified` only when the pristine source runs cleanly on all five
inputs; a mutant is `killed` when the same assertion compiles and then fails.
"""

from __future__ import annotations

import importlib.util
import inspect
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RUSTC = shutil.which("rustc") or "rustc"


def _value_pool(annotation: object, name: str) -> list[object]:
    text = str(annotation).replace("typing.", "").replace("builtins.", "")
    lowered = name.lower()
    if any(k in lowered for k in ("path", "file", "dir")):
        return STR_POOL
    if annotation is inspect.Parameter.empty:
        if any(k in lowered for k in ("n", "count", "len", "size", "idx", "num", "width")):
            return [0, 1, 2, 7, -3]
        if any(k in lowered for k in ("flag", "ok", "enabled", "strict", "is_")):
            return [True, False, True, False, True]
        return ["", "a", "abc", "  a b  ", "x-y"]
    if text in ("int", "<class 'int'>") or "int" == text:
        return [0, 1, 2, 7, -3]
    if "int" in text and "str" not in text:
        return [0, 1, 2, 7, -3]
    if "float" in text:
        return [0.0, 1.5, -2.0, 3.25, 0.5]
    if "bool" in text:
        return [True, False, True, False, True]
    if "bytes" in text:
        return [b"", b"ab", b"a b", b"x\ny", b"zz"]
    if "None" in text:
        return [None, "a", "b", "c", "d"]
    if "list" in text or "List" in text or "Sequence" in text or "Iterable" in text:
        return [[], ["a"], ["a", "b"], ["x"], ["y", "z"]]
    if "dict" in text or "Dict" in text or "Mapping" in text:
        return [{}, {"a": "b"}, {"k": "v"}, {"a": "a"}, {"b": "c"}]
    return ["", "a", "abc", "  a b  ", "x-y"]


import random
import re

STR_POOL = ["", "a", "AB", " a b ", "x\ny", "\u00e9", "0", "a,b", "<T>", "a\tb"]
INT_POOL = [0, 1, -1, 2, 7, 100]
FLOAT_POOL = [0.0, 1.5, -2.0, 3.25, 0.5]
GENERIC_POOL: list[object] = [
    "",
    "a",
    0,
    1,
    True,
    False,
    None,
    b"ab",
    [],
    ["a"],
    ["a", "b"],
    {},
    {"a": "b"},
    int,
    str,
    len,
    lambda x: x,
]


def _pool(annotation: object, name: str) -> list[object]:
    text = str(annotation).replace("typing.", "").replace("builtins.", "")
    lowered = name.lower()
    if any(k in lowered for k in ("path", "file", "dir")):
        return STR_POOL
    pools: list[list[object]] = []
    if annotation is inspect.Parameter.empty:
        if any(k in lowered for k in ("n", "count", "len", "size", "idx", "num", "width")):
            pools.append(INT_POOL)
        elif any(k in lowered for k in ("flag", "ok", "enabled", "strict")):
            pools.append([True, False])
        pools.append(STR_POOL)
        pools.append(GENERIC_POOL)
        return [v for pool in pools for v in pool]
    if "bool" in text:
        return [True, False]
    if "int" in text and "str" not in text and "print" not in text:
        return INT_POOL
    if "float" in text:
        return FLOAT_POOL
    if "bytes" in text:
        return [b"", b"ab", b"a b", b"x\ny", b"zz"]
    if "callable" in text.lower():
        return [lambda x: x, len, str, lambda *a, **k: None, None]
    if "none" in text.lower():
        return [None, "a", "abc", 0, 1]
    if "mapping" in text or "dict" in text:
        return [{}, {"a": "b"}, {"k": "v"}, {"a": 1}, {"b": None}]
    if "set" in text:
        return [set(), {"a"}, {"a", "b"}, frozenset(), {1}]
    if "tuple" in text:
        return [(), ("a",), ("a", "b"), (1, 2), ("x", 1)]
    if "list" in text or "sequence" in text or "iterable" in text:
        return [[], ["a"], ["a", "b"], [1, 2], ["x", "y"]]
    if "type" in text:
        return [int, str, float, list, dict]
    if "str" in text or "text" in text:
        return STR_POOL
    return GENERIC_POOL


def find_cases(func: object, want: int = 20, attempts: int = 1200, seed: int = 7) -> list[tuple[object, ...]] | None:
    """Search deterministic input combinations that make the function run clean."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters.values())
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params):
        return None
    if getattr(func, "__name__", "") in ("main", "cli") or any(
        tok in p.name.lower() for p in params for tok in ("fd", "fileno", "stream", "socket", "lock", "argv")
    ):
        return None
    pools = [_pool(p.annotation, p.name) for p in params]
    if not pools:
        return [()] * want
    rng = random.Random(seed)
    found: list[tuple[object, ...]] = []
    seen: set[str] = set()
    for _ in range(attempts):
        args = tuple(rng.choice(pool) for pool in pools)
        key = repr(args)
        if key in seen:
            continue
        seen.add(key)
        if _outcome(func, args)[0] == "ok":
            found.append(args)
            if len(found) >= want:
                return found
    return None


ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]+")


def _outcome(func: object, args: tuple[object, ...]) -> tuple[str, object]:
    import copy
    import signal

    def _timeout_handler(_signum: int, _frame: object) -> None:
        raise TimeoutError("execution timed out")

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(2)
    try:
        value = func(*copy.deepcopy(args))
    except SystemExit as exc:
        # Entry-point helpers call into a CLI parser; probing them would exit the
        # whole build, so they are reported as untestable rather than swallowed.
        return ("exit", f"SystemExit:{exc.code}")
    except Exception as exc:  # noqa: BLE001 - differential outcome capture
        message = ADDRESS_RE.sub("0xADDR", str(exc))
        return ("exc", f"{type(exc).__name__}:{message}")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    if callable(value) or type(value).__module__ in ("builtins",) and isinstance(value, type):
        # A returned closure or class exposes its identity through repr, which is
        # not a behaviour signal; such a source cannot be diff-tested.
        return ("opaque", "")
    return ("ok", ADDRESS_RE.sub("0xADDR", repr(value)))


_MODULE_CACHE: dict[str, object | None] = {}


def import_corpus_module(path: Path) -> object | None:
    """Import a corpus module by its package path so real dependencies resolve."""
    key = str(path)
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    parts = [path.stem]
    directory = path.parent
    while (directory / "__init__.py").exists():
        parts.insert(0, directory.name)
        directory = directory.parent
    root = str(directory)
    added = root not in sys.path
    if added:
        sys.path.insert(0, root)
    module = None
    try:
        module = importlib.import_module(".".join(parts))
    except (Exception, SystemExit):  # noqa: BLE001 - an unimportable module is a rejection
        module = None
    finally:
        if added and root in sys.path:
            sys.path.remove(root)
    _MODULE_CACHE[key] = module
    return module


def python_cases(module: object, func_name: str) -> list[tuple[object, ...]] | None:
    """Return five argument tuples on which the pristine function runs clean."""
    func = getattr(module, func_name, None)
    if func is None or not callable(func):
        return None
    cases = find_cases(func, want=5, attempts=800)
    if cases is None:
        return None
    for args in cases:
        if _outcome(func, args)[0] != "ok":
            return None
    return cases


def probe_cases(module: object, func_name: str) -> list[tuple[object, ...]] | None:
    """Wider clean-input set used to kill mutants and to check rewrites."""
    func = getattr(module, func_name, None)
    if func is None or not callable(func):
        return None
    return find_cases(func, want=24, attempts=1500) or find_cases(func, want=5, attempts=800)


def _exec_candidate(module: object, source: str, func_name: str) -> object | None:
    namespace: dict[str, object] = {}
    globals_copy = dict(module.__dict__)  # type: ignore[attr-defined]
    try:
        exec(compile(source, "<candidate>", "exec"), globals_copy, namespace)  # noqa: S102
    except (Exception, SystemExit):  # noqa: BLE001 - a syntactically bad rewrite is a rejection
        return None
    candidate = namespace.get(func_name)
    return candidate if callable(candidate) else None


def python_equivalent(module: object, func_name: str, source_b: str) -> tuple[bool, str]:
    """Compare the pristine module function against a candidate source text."""
    fn_a = getattr(module, func_name, None)
    if fn_a is None:
        return False, "missing-function"
    fn_b = _exec_candidate(module, source_b, func_name)
    if fn_b is None:
        return False, "exec-failed"
    cases = probe_cases(module, func_name)
    if cases is None:
        return False, "no-cases"
    for idx, args in enumerate(cases):
        left = _outcome(fn_a, args)
        if left[0] != "ok":
            return False, f"pristine-failed:{idx}"
        if left != _outcome(fn_b, args):
            return False, f"diverged:{idx}"
    return True, "equal"


RUST_TYPES = {
    "usize": ["0usize", "1usize", "2usize", "7usize", "255usize"],
    "u8": ["0u8", "1u8", "2u8", "7u8", "255u8"],
    "u16": ["0u16", "1u16", "2u16", "7u16", "255u16"],
    "u32": ["0u32", "1u32", "2u32", "7u32", "255u32"],
    "u64": ["0u64", "1u64", "2u64", "7u64", "255u64"],
    "i32": ["0i32", "1i32", "-1i32", "7i32", "-7i32"],
    "i64": ["0i64", "1i64", "-1i64", "7i64", "-7i64"],
    "bool": ["true", "false", "true", "false", "true"],
    "char": ["'a'", "'b'", "'-'.", "'0'", "'z'"],
    "&str": ['""', '"a"', '"abc"', '"  a b  "', '"x-y"'],
    "&[u8]": ['b""', 'b"a"', 'b"abc"', 'b" a"', 'b"x\\ny"'],
    "String": ['String::new()', '"a".to_string()', '"abc".to_string()', '" a ".to_string()', '"x-y".to_string()'],
    "&[&str]": ['&[]', '&["a"]', '&["a", "b"]', '&["x"]', '&["y", "z"]'],
    "&[String]": ['&[]', '&["a".to_string()]', '&["a".to_string(), "b".to_string()]',
                  '&["x".to_string()]', '&["y".to_string(), "z".to_string()]'],
}


def _rust_arg(ty: str, index: int) -> str | None:
    ty = ty.strip()
    if ty in RUST_TYPES:
        return RUST_TYPES[ty][index].replace("'-'.", "'-'")
    inner = None
    if ty.startswith("Option<") and ty.endswith(">"):
        inner = ty[len("Option<") : -1]
        base = _rust_arg(inner, index)
        if base is None:
            return None
        return "None" if index % 2 == 0 else f"Some({base})"
    if ty.startswith("Vec<") and ty.endswith(">"):
        inner = ty[len("Vec<") : -1]
        base = _rust_arg(inner, index)
        if base is None:
            return None
        items = ", ".join([base] * (index % 3))
        return f"vec![{items}]"
    return None


def rust_test_file(name: str, signature: str, ret: str, src_a: str, fn_a: str, src_b: str, fn_b: str, params: list[tuple[str, str]], equal: bool = True) -> str:
    args = [
        [a for a in (_rust_arg(ty, i) for _, ty in params) if a is not None]
        for i in range(5)
    ]
    if any(len(row) != len(params) for row in args):
        raise ValueError("unsupported parameter type")
    body = [src_a, src_b, "fn main() {}", "#[cfg(test)]", "mod tests {", "    use super::*;"]
    for i, row in enumerate(args):
        call_a = f"{fn_a}({', '.join(row)})"
        call_b = f"{fn_b}({', '.join(row)})"
        assertion = "assert_eq!" if equal else "assert_ne!"
        body.append(f"    #[test]\n    fn case_{i}() {{ {assertion}({call_a}, {call_b}); }}")
    body.append("}")
    return "\n".join(body) + "\n"


def rust_check(source: str, timeout: int = 60) -> tuple[bool, str]:
    """Compile and run a generated `rustc --test` file."""
    with tempfile.TemporaryDirectory(prefix="rs-eq-") as tmp:
        src = Path(tmp) / "pair.rs"
        src.write_text(source, encoding="utf-8")
        out = Path(tmp) / "pair"
        build = subprocess.run(
            [RUSTC, "--edition", "2021", "--test", "-o", str(out), str(src)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if build.returncode != 0:
            return False, "compile-failed"
        try:
            run = subprocess.run([str(out)], capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return True, "timeout"
        if run.returncode != 0:
            return True, "assert-failed"
        return True, "passed"
