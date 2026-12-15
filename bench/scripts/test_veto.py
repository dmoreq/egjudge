#!/usr/bin/env python3
"""Unit checks for the single-site veto. Run: `python3 bench/scripts/test_veto.py`."""

from __future__ import annotations

import sys

from veto import single_site_veto

PY_BASE = """def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value
"""

PY_RENAMED_CLONE = """def clamp(value, low, high):
    lo, hi = low, high
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value
"""

PY_STRUCTURAL_CLONE = """def clamp(value, low, high):
    result = value
    if result < low:
        result = low
    if result > high:
        result = high
    return result
"""

RS_BASE = """fn scaled(x: i32, y: i32) -> i32 {
    let mut total = x + y;
    if total > 10 {
        total = total - 1;
    }
    total
}
"""

CASES: list[tuple[str, str, str, str, bool]] = [
    ("python-compare", PY_BASE, PY_BASE.replace("value < low", "value <= low"), "python", True),
    ("python-is-none", "def f(x):\n    return x is None\n", "def f(x):\n    return x is not None\n", "python", True),
    ("python-in", "def f(x, xs):\n    return x in xs\n", "def f(x, xs):\n    return x not in xs\n", "python", True),
    ("python-int-bump", "def f(x):\n    return x + 1\n", "def f(x):\n    return x + 2\n", "python", True),
    ("python-boolop", "def f(a, b):\n    return a and b\n", "def f(a, b):\n    return a or b\n", "python", True),
    (
        "python-boolop-uniform",
        "def f(a, b, c):\n    return a and b and c\n",
        "def f(a, b, c):\n    return a or b or c\n",
        "python",
        True,
    ),
    ("python-not-drop", "def f(a):\n    return not a\n", "def f(a):\n    return a\n", "python", True),
    ("python-renamed-clone", PY_BASE, PY_RENAMED_CLONE, "python", False),
    ("python-structural-clone", PY_BASE, PY_STRUCTURAL_CLONE, "python", False),
    ("python-unrelated", PY_BASE, "def f(x):\n    return len(x)\n", "python", False),
    ("rust-binop", RS_BASE, RS_BASE.replace("x + y", "x - y"), "rust", True),
    ("rust-compare", RS_BASE, RS_BASE.replace("total > 10", "total >= 10"), "rust", True),
    ("rust-boolop", RS_BASE, RS_BASE.replace("total > 10", "total > 10 && x > y"), "rust", False),
    ("rust-connector", RS_BASE, RS_BASE.replace("if total > 10", "if total > 10 || y > 0"), "rust", False),
    (
        "rust-renamed-clone",
        RS_BASE,
        RS_BASE.replace("x", "left").replace("y", "right").replace("total", "acc"),
        "rust",
        False,
    ),
    (
        "rust-renamed-plus-one-site",
        RS_BASE,
        RS_BASE.replace("x", "left").replace("y", "right").replace("total", "acc").replace("left + right", "left - right"),
        "rust",
        True,
    ),
]


def main() -> int:
    failures = []
    for name, left, right, language, want in CASES:
        got = single_site_veto(left, right, language)
        status = "ok" if got == want else "FAIL"
        print(f"{status:4} {name}: veto={got} want={want}")
        if got != want:
            failures.append(name)
    if failures:
        print(f"\n{len(failures)} failing: {', '.join(failures)}")
        return 1
    print(f"\nall {len(CASES)} veto cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
