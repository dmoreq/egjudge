#!/usr/bin/env python3
"""PyTorch-vs-Rust embedding parity gate (`max |delta| <= 2e-3`).

The reference side runs the exported FP32 checkpoint through PyTorch; the runtime
side runs `eg-judge embed` on the INT8 checkpoint in F16. The script prints the
max and mean absolute delta plus the mean cosine, and exits non-zero when the max
delta exceeds the tolerance (playbook §7 step 5: no silent gate relaxation).

Usage:
    python3 scripts/verify_parity.py --reference .tmp/checkpoints/opt1 \
        --registry .tmp/models-opt1 --language python --dtype f16 --samples 32
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

try:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast
    _IMPORT_ERR: Exception | None = None
except ImportError as exc:  # pragma: no cover - --ref-json runs without torch
    torch = None  # type: ignore[assignment]
    load_file = None  # type: ignore[assignment]
    AutoConfig = AutoModel = AutoTokenizer = PreTrainedTokenizerFast = None  # type: ignore[assignment]
    _IMPORT_ERR = exc


def load_reference(checkpoint: Path):
    """Load either an HF checkpoint dir or an exported eg-judge checkpoint dir."""
    if (checkpoint / "config.json").is_file():
        return AutoTokenizer.from_pretrained(str(checkpoint)), AutoModel.from_pretrained(
            str(checkpoint), dtype=torch.float32
        ).eval()
    config = AutoConfig.from_pretrained(str(checkpoint / "encoder"))
    model = AutoModel.from_config(config)
    state = load_file(str(checkpoint / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(checkpoint / "tokenizer" / "tokenizer.json"))
    if tokenizer.pad_token is None and getattr(config, "pad_token_id", None) is not None:
        tokenizer.pad_token_id = config.pad_token_id
    return tokenizer, model.to(torch.float32).eval()


def torch_embeddings(checkpoint: Path, texts: list[str], max_len: int) -> list[list[float]]:
    tokenizer, model = load_reference(checkpoint)
    out: list[list[float]] = []
    with torch.no_grad():
        for start in range(0, len(texts), 8):
            chunk = texts[start : start + 8]
            tokens = tokenizer(chunk, padding=True, truncation=True, max_length=max_len,
                              return_tensors="pt")
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            out.extend(pooled.to(torch.float32).tolist())
    return out


def rust_embeddings(registry: Path, language: str, dtype: str, texts: list[str],
                    max_len: int, binary: str = "eg-judge") -> list[list[float]]:
    payload = "\n".join(json.dumps({"text": text}) for text in texts) + "\n"
    proc = subprocess.run(
        [binary, "embed", "--stdin", "--model", str(registry), "--language", language,
         "--dtype", dtype, "--device", "cpu", "--max-len", str(max_len)],
        input=payload, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"eg-judge embed failed: {proc.stderr[-400:]}")
    out = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out.append(row.get("embedding") or row.get("vector") or [])
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="", help="FP32 checkpoint directory (PyTorch side)")
    parser.add_argument("--registry", default="", help="model registry root served by eg-judge")
    parser.add_argument("--export-ref", default="", help="export PyTorch reference embeddings JSON and exit")
    parser.add_argument("--ref-json", default="", help="pre-exported reference embeddings JSON (skip PyTorch)")
    parser.add_argument("--language", default="python")
    parser.add_argument("--dtype", default="f16")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--dataset", default="", help="JSONL to pull texts from (text_a column)")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--tolerance", type=float, default=2e-3)
    parser.add_argument("--bin", default="", help="path to eg-judge binary")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.export_ref:
        if _IMPORT_ERR is not None:
            sys.exit(f"verify_parity.py --export-ref needs torch, safetensors and transformers: {_IMPORT_ERR}")
        if args.dataset:
            rows = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
            texts = [row["text_a"] for row in rows][: args.samples]
        else:
            texts = [
                "def add(a, b):\n    return a + b\n",
                "def clamp(value, low, high):\n    if value < low:\n        return low\n    return value\n",
            ][: args.samples]
        refs = torch_embeddings(Path(args.reference or args.export_ref), texts, args.max_len)
        payload = {"max_len": args.max_len, "texts": texts, "embeddings": refs}
        out_p = Path(args.out or "parity_ref.json")
        out_p.write_text(json.dumps(payload), encoding="utf-8")
        print(f"Exported {len(refs)} reference embeddings to {out_p}")
        return 0

    binary = args.bin
    if not binary:
        rel = Path(__file__).resolve().parents[1] / "target" / "release" / "eg-judge"
        binary = str(rel) if rel.is_file() else "eg-judge"

    if args.ref_json:
        blob = json.loads(Path(args.ref_json).read_text(encoding="utf-8"))
        texts = blob["texts"]
        reference = blob["embeddings"]
        max_len = int(blob.get("max_len", args.max_len))
    else:
        if _IMPORT_ERR is not None:
            sys.exit(f"verify_parity.py needs torch, safetensors and transformers (or --ref-json): {_IMPORT_ERR}")
        if args.dataset:
            rows = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
            texts = [row["text_a"] for row in rows][: args.samples]
        else:
            texts = [
                "def add(a, b):\n    return a + b\n",
                "def clamp(value, low, high):\n    if value < low:\n        return low\n    return value\n",
                "class Cache:\n    def __init__(self):\n        self.items = {}\n",
            ][: args.samples]
        max_len = args.max_len
        reference = torch_embeddings(Path(args.reference), texts, max_len)

    if not args.registry:
        raise SystemExit("--registry is required unless --export-ref is set")
    runtime = rust_embeddings(Path(args.registry), args.language, args.dtype, texts, max_len, binary)
    if len(reference) != len(runtime):
        raise SystemExit(f"row count mismatch: torch {len(reference)} vs rust {len(runtime)}")
    if not reference or not reference[0]:
        raise SystemExit("empty embedding from one side")

    max_delta = 0.0
    deltas: list[float] = []
    cosines: list[float] = []
    for left, right in zip(reference, runtime):
        if len(left) != len(right):
            raise SystemExit(f"dimension mismatch: {len(left)} vs {len(right)}")
        row_delta = max(abs(a - b) for a, b in zip(left, right))
        max_delta = max(max_delta, row_delta)
        deltas.append(row_delta)
        dot = sum(a * b for a, b in zip(left, right))
        na = sum(a * a for a in left) ** 0.5
        nb = sum(b * b for b in right) ** 0.5
        cosines.append(dot / (na * nb) if na and nb else 0.0)

    report = {
        "samples": len(reference),
        "dtype": args.dtype,
        "max_abs_delta": round(max_delta, 6),
        "mean_abs_delta": round(sum(deltas) / len(deltas), 6),
        "min_cosine": round(min(cosines), 6),
        "mean_cosine": round(sum(cosines) / len(cosines), 6),
        "tolerance": args.tolerance,
        "pass": max_delta <= args.tolerance,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
