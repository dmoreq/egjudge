#!/usr/bin/env python3
"""Write FP16 and INT8 variants of a sentence-encoder checkpoint.

Layout produced (safetensors):

- FP16: every tensor cast to F16.
- INT8: `name.q8` (U8-encoded I8) + `name.scale` (F32, one per output row); norms and 1-D tensors stay F16.

`eg-judge` keeps `tok_embeddings` in INT8 on device and dequantises linear layers into `--dtype`.

Usage:
    .venv/bin/python scripts/quantize_owl.py --model .models/checkpoint --formats fp16,int8
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUP = 64


def quantise_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = tensor.shape[0]
    flat = tensor.reshape(rows, -1).float()
    scale = flat.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    quantised = (flat / scale.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    return quantised, scale


def is_quantisable(name: str, tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and tensor.shape[1] % GROUP == 0


def convert(source: torch.Tensor, fmt: str, name: str) -> dict[str, torch.Tensor]:
    if not is_quantisable(name, source) or fmt == "fp16":
        return {name: source.to(torch.float16)}
    if fmt == "int8":
        q, s = quantise_int8(source)
        # safetensors readers in candle do not decode I8; store the same bytes as U8.
        return {f"{name}.q8": q.view(torch.uint8), f"{name}.scale": s}
    raise ValueError(f"unsupported format {fmt!r}; expected fp16 or int8")


def write_variant(root: str, out: str, fmt: str, state: dict[str, torch.Tensor]) -> int:
    tensors: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        tensors.update(convert(tensor, fmt, name))
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"))
    os.makedirs(os.path.join(out, "encoder"), exist_ok=True)
    shutil.copy2(os.path.join(root, "encoder", "config.json"), os.path.join(out, "encoder", "config.json"))
    os.makedirs(os.path.join(out, "tokenizer"), exist_ok=True)
    shutil.copy2(os.path.join(root, "tokenizer", "tokenizer.json"), os.path.join(out, "tokenizer", "tokenizer.json"))
    tok_cfg = os.path.join(root, "tokenizer", "tokenizer_config.json")
    if os.path.exists(tok_cfg):
        shutil.copy2(tok_cfg, os.path.join(out, "tokenizer", "tokenizer_config.json"))
    recipe = os.path.join(root, "recipe.json")
    if os.path.exists(recipe):
        shutil.copy2(recipe, os.path.join(out, "recipe.json"))
    with open(os.path.join(root, "lazy.json")) as handle:
        lazy = json.load(handle)
    lazy["weight_format"] = fmt
    with open(os.path.join(out, "lazy.json"), "w") as handle:
        json.dump(lazy, handle, indent=2, sort_keys=True)
        handle.write("\n")
    size = os.path.getsize(os.path.join(out, "model.safetensors"))
    print(f"{fmt:5} -> {out}  {size / 1e6:6.1f} MB")
    return size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.join(REPO_ROOT, ".models", "owl"))
    parser.add_argument("--formats", default="fp16,int8")
    args = parser.parse_args()

    root = os.path.abspath(args.model)
    state = load_file(os.path.join(root, "model.safetensors"))
    total = sum(value.numel() for value in state.values())
    print(f"source {root}: {len(state)} tensors, {total / 1e6:.1f}M parameters")
    for fmt in args.formats.split(","):
        write_variant(root, f"{root}-{fmt}", fmt.strip(), state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
