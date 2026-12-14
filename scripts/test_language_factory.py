#!/usr/bin/env python3
"""Checks for the language factory header. Run: `python3 scripts/test_language_factory.py`."""

from __future__ import annotations

import sys

from language_factory import code_header, header_tokens

PY = """def clamp(value: int, low: int, high: int) -> int:
    if value < low:
        return low
    if value > high:
        return high
    return value
"""

RS = """fn scaled(x: i32, y: i32) -> i32 {
    let mut total = x + y;
    if total > 10 {
        return total - 1;
    }
    total
}
"""

CASES = [
    ("python-arity", PY, "python", "arity3"),
    ("python-callee-excluded", PY, "python", None),
    ("python-flow-if", PY, "python", "flow:ifx2"),
    ("rust-arity", RS, "rust", "arity2"),
    ("rust-flow-ret", RS, "rust", "flow:retx1"),
]


def main() -> int:
    failures = []
    for name, text, language, expected in CASES:
        tokens = header_tokens(text, language)
        if expected is None:
            ok = not any(token == f"call:{language_string(text)}" for token in tokens)
        else:
            ok = expected in tokens
        print(f"{'ok' if ok else 'FAIL':4} {name}: {tokens}")
        if not ok:
            failures.append(name)
    header = code_header(PY, "python")
    bounded = len(header.split()) <= 40
    print(f"{'ok' if bounded else 'FAIL':4} header-bound: {len(header.split())} words")
    if not bounded:
        failures.append("header-bound")
    dropped = code_header(PY, "python", keep=0.5, seed=3)
    print(f"{'ok' if len(dropped) <= len(header) else 'FAIL':4} header-dropout: {dropped!r}")
    if len(dropped) > len(header):
        failures.append("header-dropout")
    if failures:
        print(f"\n{len(failures)} failing: {', '.join(failures)}")
        return 1
    print(f"\nall {len(CASES) + 2} header cases pass")
    return 0


def language_string(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("def "):
            return stripped.split("def ", 1)[1].split("(", 1)[0].strip()
        if stripped.startswith("fn "):
            return stripped.split("fn ", 1)[1].split("(", 1)[0].strip()
    return ""


if __name__ == "__main__":
    sys.exit(main())
