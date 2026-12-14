#!/usr/bin/env python3
"""Opt-6 `late-fusion-v1`: combine the bi-encoder score with deterministic features.

The fusion is fitted on the Dev-Calibration set only and applied once to the frozen
suite. Features are computed from the code text plus the arm's cosine, so no extra
model is needed at serve time:

| feature | definition |
| :--- | :--- |
| `cosine` | bi-encoder similarity from the arm JSONL |
| `veto` | single-site AST veto (1 when it fires) |
| `callee_jaccard` | Jaccard over called function names |
| `arity_delta` | `|arity(a) - arity(b)|`, normalised by the larger arity |
| `cfg_cosine` | cosine over control-flow keyword counts (if/for/while/match/return) |

Logistic regression is plain gradient descent, so the script has no scikit-learn
dependency. `--fit` writes weights; `--apply` rewrites an arm JSONL to a new arm
name with fused scores and decisions at `--threshold`.

Usage:
    python3 bench/scripts/late_fusion.py --fit --arm-jsonl bench/dev/results/arm-metal.jsonl \
        --out bench/dev/late_fusion.json
    python3 bench/scripts/late_fusion.py --apply --arm-jsonl bench/results/arm-metal.jsonl \
        --weights bench/dev/late_fusion.json --arm-label opt6-late-fusion \
        --out bench/results/arm-opt6.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bench" / "scripts"))

from veto import single_site_veto  # noqa: E402

CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
FLOW_WORDS = ("if", "for", "while", "match", "return", "except", "elif", "loop")
FEATURES = ("cosine", "veto", "callee_jaccard", "arity_delta", "cfg_cosine")


def callees(text: str) -> set[str]:
    return {match.group(1) for match in CALL_RE.finditer(text)} - {
        "if", "for", "while", "match", "return", "print", "self", "fn", "def"}


def arity(text: str) -> int:
    start = text.find("(")
    if start < 0:
        return 0
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return len([part for part in text[start + 1 : index].split(",") if part.strip()])
    return 0


def flow_vector(text: str) -> list[float]:
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
    counts = [float(words.count(word)) for word in FLOW_WORDS]
    norm = math.sqrt(sum(value * value for value in counts))
    return [value / norm for value in counts] if norm else counts


def features(row: dict, texts: dict[str, tuple[str, str]],
             dropped: set[str] | None = None) -> list[float]:
    text_a, text_b = texts[row["pair_id"]]
    left, right = callees(text_a), callees(text_b)
    union = left | right
    jaccard = len(left & right) / len(union) if union else 0.0
    arity_a, arity_b = arity(text_a), arity(text_b)
    scale = max(arity_a, arity_b, 1)
    vec_a, vec_b = flow_vector(text_a), flow_vector(text_b)
    cfg = sum(a * b for a, b in zip(vec_a, vec_b))
    veto = 1.0 if single_site_veto(text_a, text_b, row.get("language", "python")) else 0.0
    vals = [float(row.get("score") or 0.0), veto, jaccard, abs(arity_a - arity_b) / scale, cfg]
    if dropped:
        vals = [0.0 if name in dropped else val for name, val in zip(FEATURES, vals)]
    return vals


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, value))))


def fit(rows: list[dict], texts: dict[str, tuple[str, str]], epochs: int = 4000,
        lr: float = 0.5, dropped: set[str] | None = None) -> dict:
    matrix = [features(row, texts, dropped) for row in rows]
    labels = [1.0 if int(row["label"]) == 1 else 0.0 for row in rows]
    means = [sum(row[i] for row in matrix) / len(matrix) for i in range(len(FEATURES))]
    spreads = []
    for i in range(len(FEATURES)):
        variance = sum((row[i] - means[i]) ** 2 for row in matrix) / len(matrix)
        spreads.append(math.sqrt(variance) or 1.0)
    standardised = [[(row[i] - means[i]) / spreads[i] for i in range(len(FEATURES))] for row in matrix]
    weights = [0.0] * len(FEATURES)
    bias = 0.0
    for _ in range(epochs):
        grad_w = [0.0] * len(FEATURES)
        grad_b = 0.0
        for row, label in zip(standardised, labels):
            predicted = sigmoid(bias + sum(w * x for w, x in zip(weights, row)))
            error = predicted - label
            grad_b += error
            for i in range(len(FEATURES)):
                grad_w[i] += error * row[i]
        n = len(standardised)
        bias -= lr * grad_b / n
        for i in range(len(FEATURES)):
            weights[i] -= lr * (grad_w[i] / n + 1e-4 * weights[i])
    return {"features": list(FEATURES), "weights": weights, "bias": bias,
            "means": means, "spreads": spreads, "dropped": sorted(dropped or ()), "n": len(rows)}


def score(row: dict, weights: dict, texts: dict[str, tuple[str, str]]) -> float:
    dropped = set(weights.get("dropped") or ())
    raw = features(row, texts, dropped)
    total = weights["bias"]
    for i, name in enumerate(weights["features"]):
        if name != FEATURES[i]:
            raise SystemExit(f"feature order mismatch at {i}: {name} vs {FEATURES[i]}")
        standard = (raw[i] - weights["means"][i]) / weights["spreads"][i]
        total += weights["weights"][i] * standard
    return sigmoid(total)


def load_texts(dataset_paths: list[str]) -> dict[str, tuple[str, str]]:
    texts: dict[str, tuple[str, str]] = {}
    for path in dataset_paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts[row["pair_id"]] = (row["text_a"], row["text_b"])
    return texts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-jsonl", required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--weights", default="")
    parser.add_argument("--arm-label", default="opt6-late-fusion")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--drop-features", nargs="*", default=[], help="feature names to zero out")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.arm_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = load_texts(args.datasets)
    rows = [row for row in rows if row["pair_id"] in texts]
    if not rows:
        raise SystemExit("arm JSONL and datasets do not overlap")

    if args.fit:
        weights = fit(rows, texts, dropped=set(args.drop_features))
        Path(args.out).write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
        correct = sum(1 for row in rows
                      if (score(row, weights, texts) >= args.threshold) == (int(row["label"]) == 1))
        print(json.dumps({"n": len(rows), "dev_accuracy": round(correct / len(rows), 4),
                          "weights": dict(zip(FEATURES, [round(w, 4) for w in weights["weights"]]))}, indent=2))
        return 0

    if not args.apply or not args.weights:
        raise SystemExit("pass --fit or --apply --weights FILE")
    weights = json.loads(Path(args.weights).read_text(encoding="utf-8"))
    out_rows = []
    for row in rows:
        fused = score(row, weights, texts)
        new_row = dict(row)
        new_row["arm"] = args.arm_label
        new_row["score"] = round(fused, 6)
        new_row["decision"] = "duplicate" if fused >= args.threshold else "distinct"
        new_row["threshold"] = args.threshold
        out_rows.append(new_row)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in out_rows) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(out_rows), "arm": args.arm_label, "out": str(out),
                      "threshold": args.threshold}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
