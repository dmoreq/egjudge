#!/usr/bin/env python3
"""Write FP16 and INT8 variants of a sentence-encoder checkpoint.

Layout produced (safetensors):

- FP16: every tensor cast to F16.
- INT8: `name.q8` (U8-encoded I8) + `name.scale` (F32, one per output row); norms and 1-D tensors stay F16.

`eg-judge` keeps `tok_embeddings` in INT8 on device and dequantises linear layers into `--dtype`.

Usage:
    .venv/bin/python scripts/quantize.py --model <checkpoint-dir> --formats fp16,int8
    .venv/bin/python scripts/quantize.py --model <checkpoint-dir> --formats int8 --verify
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError as exc:  # the tool runs from a prepared venv, never from the runtime crate
    sys.exit(f"quantize.py needs torch and safetensors installed: {exc}")

# Only 2-D weights whose row width is a multiple of this value are quantised; 1-D tensors (norms,
# biases) stay F16 because the runtime dequantiser reshapes the scale to `(rows, 1)`. The width
# rule itself is not required by the loader: it keeps the published `engram/` variants byte-stable,
# so do not relax it without re-quantising and re-publishing both checkpoints.
GROUP = 64
# `--verify` fails below this per-row cosine floor and above this per-row relative max-delta. The
# cosine catches a broken byte encoding; the per-row relative delta catches a scale error, which
# leaves direction (and therefore cosine) intact: a uniform `amax / 128` mistake or one mis-scaled
# row both show up here even when that row is small relative to the tensor maximum. A correct
# per-row INT8 round trip sits near `amax / 254` per element (about 0.4% of the row magnitude).
VERIFY_COSINE_FLOOR = 0.99
VERIFY_MAX_REL_DELTA = 0.05


def quantise_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = tensor.shape[0]
    flat = tensor.reshape(rows, -1).float()
    scale = flat.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    quantised = (flat / scale.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    return quantised, scale


def is_quantisable(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and tensor.shape[1] % GROUP == 0


def convert(source: torch.Tensor, fmt: str, name: str) -> dict[str, torch.Tensor]:
    if not is_quantisable(source) or fmt == "fp16":
        return {name: source.to(torch.float16)}
    if fmt == "int8":
        q, s = quantise_int8(source)
        # safetensors readers in candle do not decode I8; store the same bytes as U8.
        return {f"{name}.q8": q.view(torch.uint8), f"{name}.scale": s}
    raise ValueError(f"unsupported format {fmt!r}; expected fp16 or int8")


def dequantise_int8(q8: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Rebuild a row-block from the stored U8 bytes exactly as the Rust loader does.

    `q8` is the tensor that lands in safetensors, so reinterpreting its bits (rather than casting)
    is what catches a writer that saturates signed values on the way to U8.
    """
    signed = q8.view(torch.int8).to(dtype)
    return (signed * scale.to(dtype).unsqueeze(1)).to(torch.float32)


def verify_int8(state: dict[str, torch.Tensor], dtype: torch.dtype = torch.float16) -> int:
    """Round-trip the emitted INT8 bytes and report the error against the source weights."""
    if any(name.endswith(".q8") for name in state):
        print(
            "verify: source checkpoint is already INT8; pass an F16/F32 checkpoint",
            file=sys.stderr,
        )
        return 1
    worst_delta = 0.0
    worst_relative = 0.0
    worst_cosine = 1.0
    checked = 0
    for name, source in state.items():
        if not is_quantisable(source) or any(name.endswith(sfx) for sfx in (".q8", ".scale")):
            continue
        if not torch.isfinite(source).all():
            print(f"verify: {name} has non-finite values", file=sys.stderr)
            return 1
        emitted = convert(source, "int8", name)
        restored = dequantise_int8(emitted[f"{name}.q8"], emitted[f"{name}.scale"], dtype)
        original = source.reshape(source.shape[0], -1).float()
        error = (restored - original).abs()
        delta = error.max().item()
        cosine = torch.nn.functional.cosine_similarity(restored, original, dim=1)
        # An all-zero row has no direction and no relative scale; excluding it keeps a legitimate
        # zero row from failing, and per-row ratios keep a small mis-scaled row visible.
        row_magnitude = original.abs().amax(dim=1)
        informative = row_magnitude > 0
        if bool(informative.any()):
            row_relative = (error.amax(dim=1)[informative] / row_magnitude[informative]).max()
            relative = row_relative.item()
            row_min = cosine[informative].min().item()
        else:
            relative = 0.0
            row_min = 1.0
        checked += 1
        worst_delta = max(worst_delta, delta)
        worst_relative = max(worst_relative, relative)
        worst_cosine = min(worst_cosine, row_min)
        print(
            f"verify {name:44} max|delta| {delta:.5f}  rel {relative:.4f}  "
            f"min row cosine {row_min:.6f}"
        )
    if checked == 0:
        print("verify: no quantisable 2-D tensor found", file=sys.stderr)
        return 1
    print(
        f"verify: {checked} tensors, max|delta| {worst_delta:.5f}, "
        f"worst relative {worst_relative:.4f}, min row cosine {worst_cosine:.6f} "
        f"(floors {VERIFY_COSINE_FLOOR} / {VERIFY_MAX_REL_DELTA})"
    )
    failed = False
    if worst_cosine < VERIFY_COSINE_FLOOR:
        print("verify: FAILED per-row cosine floor", file=sys.stderr)
        failed = True
    if worst_relative > VERIFY_MAX_REL_DELTA:
        print("verify: FAILED relative max-delta floor", file=sys.stderr)
        failed = True
    if failed:
        return 1
    print("verify: PASS")
    return 0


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
    parser.add_argument(
        "--model",
        required=True,
        help="checkpoint directory holding model.safetensors, encoder/, tokenizer/ and lazy.json",
    )
    parser.add_argument("--formats", default="fp16,int8")
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "report the INT8 round-trip max|delta|, per-row relative error, and per-row cosine, "
            "then exit without writing"
        ),
    )
    args = parser.parse_args()

    root = os.path.abspath(args.model)
    state = load_file(os.path.join(root, "model.safetensors"))
    total = sum(value.numel() for value in state.values())
    print(f"source {root}: {len(state)} tensors, {total / 1e6:.1f}M parameters")
    if args.verify:
        return verify_int8(state)
    for fmt in args.formats.split(","):
        write_variant(root, f"{root}-{fmt}", fmt.strip(), state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
