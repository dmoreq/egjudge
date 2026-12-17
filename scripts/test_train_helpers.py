#!/usr/bin/env python3
"""Unit tests for trainer layer selection, dual-view rename, and late fusion."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "bench" / "scripts"))

from late_fusion import FEATURES, features  # noqa: E402
from train_bi_encoder import alpha_rename, select_layers  # noqa: E402
from train_mrl import apply_task_prefix  # noqa: E402


def test_select_layers_keeps_highest_influence() -> None:
    influence = [0.42, 0.11, 0.55, 0.08, 0.39, 0.05, 0.61, 0.44, 0.12, 0.50]
    kept = select_layers(influence, 6)
    assert kept == [0, 2, 4, 6, 7, 9], f"unexpected kept layers: {kept}"


def test_alpha_rename_on_raw_vs_header() -> None:
    raw = "def add_pair(first, second):\n    total = first + second\n    return total\n"
    renamed = alpha_rename(raw)
    assert "first" not in renamed and "total" not in renamed, renamed
    assert "v0" in renamed and "v1" in renamed, renamed

    rs = "fn sum_pair(left: i32, right: i32) -> i32 {\n    let total = left + right;\n    total\n}\n"
    rs_renamed = alpha_rename(rs, "rust")
    assert "left" not in rs_renamed and "total" not in rs_renamed, rs_renamed
    assert "v0" in rs_renamed and "v1" in rs_renamed, rs_renamed


def test_late_fusion_drop_features() -> None:
    row = {"pair_id": "p1", "score": 0.8, "language": "python"}
    texts = {
        "p1": (
            "def f(a):\n    return helper(a)\n",
            "def g(b):\n    return helper(b)\n",
        )
    }
    full = features(row, texts)
    dropped = features(row, texts, dropped={"callee_jaccard"})
    idx = FEATURES.index("callee_jaccard")
    assert abs(full[idx] - (1.0 / 3.0)) < 1e-6, full
    assert dropped[idx] == 0.0, dropped
    assert dropped[0] == full[0] == 0.8


def test_mrl_task_prefixes() -> None:
    assert apply_task_prefix("code", "def a(): pass", "def b(): pass") == ("def a(): pass", "def b(): pass")
    assert apply_task_prefix("nl_code", "find user", "def find_user(): pass") == ("query: find user", "def find_user(): pass")
    assert apply_task_prefix("nl_memory", "db lock", "use WAL") == ("query: db lock", "memory: use WAL")


def main() -> int:
    test_select_layers_keeps_highest_influence()
    test_alpha_rename_on_raw_vs_header()
    test_late_fusion_drop_features()
    test_mrl_task_prefixes()
    print("all 4 train/fusion helper tests pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
