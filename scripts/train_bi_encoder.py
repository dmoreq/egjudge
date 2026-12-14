#!/usr/bin/env python3
"""Distil `ettin-encoder-32m` into a 6-layer bi-encoder checkpoint for `eg-judge`.

The student keeps the teacher embeddings and the first `--layers` blocks, then adds
mean pooling and L2 normalisation (no trained head). Objective, per pair:

- distillation: cosine distance to the frozen teacher embedding (the teacher
  defines the metric space, so a 6-layer student can match it without labels),
- supervised contrastive: InfoNCE across the duplicate pairs in the batch, which
  forces distinct sources apart at a low temperature,
- near-miss margin: `relu(cos - margin)` on `label=0` pairs, which teaches the
  encoder that a one-site mutant is not a duplicate even at high cosine.

The run is CPU-hostile and GPU-bound; it prints a flushed progress line every
60 seconds with the current loss, completion percentage, ETA and VRAM.

Usage (Colab T4):
    python3 scripts/train_bi_encoder.py --train /content/train.jsonl \
        --out-dir /content/out/py-v2-opt0 --epochs 2 --batch-size 32

The exported layout matches what `eg-judge` loads:
    model.safetensors, encoder/config.json, tokenizer/tokenizer.json,
    lazy.json, recipe.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer
except ImportError as exc:  # pragma: no cover - the trainer never runs at runtime
    sys.exit(f"train_bi_encoder.py needs torch, safetensors and transformers: {exc}")

LOG_EVERY_S = 60
EXPORT_PATTERNS = ("embeddings.", "layers.", "final_norm.")


def log(message: str) -> None:
    print(message, flush=True)


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * weights).sum(dim=1)
    return summed / weights.sum(dim=1).clamp(min=1e-6)


def encode(model, tokenizer, texts: list[str], max_len: int, device: str, batch: int,
           amp: bool) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch):
            chunk = texts[start : start + batch]
            tokens = tokenizer(chunk, padding=True, truncation=True, max_length=max_len,
                               return_tensors="pt").to(device)
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=amp):
                hidden = model(**tokens).last_hidden_state
            pooled = mean_pool(hidden.float(), tokens["attention_mask"])
            outs.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(outs) if outs else torch.zeros(0, 384)


def build_student(teacher, layers: int):
    config = teacher.config
    config.num_hidden_layers = layers
    if getattr(config, "layer_types", None):
        config.layer_types = list(config.layer_types)[:layers]
    student = type(teacher)(config)
    teacher_state = teacher.state_dict()
    own = student.state_dict()
    copied, missing = {}, []
    for key, tensor in own.items():
        if not key.startswith(EXPORT_PATTERNS):
            continue
        source = teacher_state.get(key)
        if source is not None and source.shape == tensor.shape:
            copied[key] = source
        else:
            missing.append(key)
    # `strict=False` is banned: an unmatched key means the pruning map is wrong.
    if missing:
        raise SystemExit(f"student keys without a teacher match: {missing[:5]} ({len(missing)} total)")
    student.load_state_dict(copied, strict=False)
    unexpected = [k for k in student.state_dict() if k not in copied]
    if unexpected:
        raise SystemExit(f"student tensors left uninitialised: {unexpected[:5]}")
    return student


def export(student, tokenizer, out_dir: Path, threshold: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    state = student.state_dict()
    keep = {name: tensor.detach().to(torch.float32).contiguous() for name, tensor in state.items()
            if name.startswith(EXPORT_PATTERNS)}
    expected = {"embeddings.tok_embeddings.weight", "embeddings.norm.weight", "final_norm.weight"}
    for index in range(student.config.num_hidden_layers):
        for part in ("attn.Wqkv.weight", "attn.Wo.weight", "mlp.Wi.weight", "mlp.Wo.weight", "mlp_norm.weight"):
            expected.add(f"layers.{index}.{part}")
        if index > 0:
            expected.add(f"layers.{index}.attn_norm.weight")
    missing = sorted(expected - set(keep))
    if missing:
        raise SystemExit(f"export missing tensors: {missing[:5]} ({len(missing)} total)")
    extra = sorted(set(keep) - expected)
    if extra:
        raise SystemExit(f"export has unexpected tensors: {extra[:5]}")
    save_file(keep, str(out_dir / "model.safetensors"))

    config = student.config.to_dict()
    config["architectures"] = ["ModernBertForMaskedLM"]
    (out_dir / "encoder").mkdir(exist_ok=True)
    (out_dir / "encoder" / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    (out_dir / "tokenizer").mkdir(exist_ok=True)
    tokenizer.backend_tokenizer.save(str(out_dir / "tokenizer" / "tokenizer.json"))
    tokenizer_path = out_dir / "tokenizer" / "tokenizer.json"
    blob = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    # The runtime rejects a truncated tokenizer: masking is the model's job.
    blob.pop("truncation", None)
    tokenizer_path.write_text(json.dumps(blob), encoding="utf-8")

    (out_dir / "lazy.json").write_text(json.dumps({
        "checkpoint": "engram/python-6l",
        "encoder": {},
        "head_layers": 0,
        "pooling": "mean",
        "qtype_noul": 2,
        "temperature": [1.0, 1.0, 1.0],
        "weight_format": "fp32",
        "weight_prefix": "",
    }, indent=2), encoding="utf-8")
    (out_dir / "recipe.json").write_text(json.dumps({"threshold": threshold}), encoding="utf-8")
    return {"tensors": len(keep), "layers": student.config.num_hidden_layers}


def load_pairs(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("language") not in (None, "python"):
            continue
        rows.append({"a": row["text_a"], "b": row["text_b"], "label": int(row["label"])})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="jhu-clsp/ettin-encoder-32m")
    parser.add_argument("--train", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encode-batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--distill-weight", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    amp = args.device.startswith("cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModel.from_pretrained(args.teacher, dtype=torch.float32).to(args.device).eval()
    log(f"teacher {args.teacher}: {sum(p.numel() for p in teacher.parameters())/1e6:.1f}M params, "
        f"{teacher.config.num_hidden_layers} layers, hidden {teacher.config.hidden_size}")

    pairs = load_pairs(Path(args.train))
    random.shuffle(pairs)
    split = max(1, int(len(pairs) * args.holdout))
    holdout, train_rows = pairs[:split], pairs[split:]
    log(f"pairs train={len(train_rows)} holdout={len(holdout)} positives="
        f"{sum(r['label'] for r in train_rows)}")

    unique = sorted({r["a"] for r in pairs} | {r["b"] for r in pairs})
    log(f"encoding {len(unique)} unique snippets with the teacher")
    teacher_vectors = encode(teacher, tokenizer, unique, args.max_len, args.device,
                             args.encode_batch, amp)
    teacher_of = {text: teacher_vectors[i] for i, text in enumerate(unique)}

    student = build_student(teacher, args.layers).to(args.device)
    trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    log(f"student {args.layers}L: {trainable/1e6:.1f}M trainable params")
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_rows) / args.batch_size) * args.epochs
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def pair_loss(rows: list[dict]) -> tuple[torch.Tensor, dict]:
        tokens_a = tokenizer([r["a"] for r in rows], padding=True, truncation=True,
                             max_length=args.max_len, return_tensors="pt").to(args.device)
        tokens_b = tokenizer([r["b"] for r in rows], padding=True, truncation=True,
                             max_length=args.max_len, return_tensors="pt").to(args.device)
        hidden_a = student(**tokens_a).last_hidden_state
        hidden_b = student(**tokens_b).last_hidden_state
        z_a = F.normalize(mean_pool(hidden_a.float(), tokens_a["attention_mask"]), dim=-1)
        z_b = F.normalize(mean_pool(hidden_b.float(), tokens_b["attention_mask"]), dim=-1)
        labels = torch.tensor([r["label"] for r in rows], device=args.device)
        target_a = torch.stack([teacher_of[r["a"]] for r in rows]).to(args.device)
        target_b = torch.stack([teacher_of[r["b"]] for r in rows]).to(args.device)
        distill = 1.0 - F.cosine_similarity(z_a, target_a, dim=-1).mean()
        distill = distill + 1.0 - F.cosine_similarity(z_b, target_b, dim=-1).mean()
        cosine = (z_a * z_b).sum(dim=-1)
        contrastive = torch.zeros((), device=args.device)
        positive = labels == 1
        if positive.sum() > 1:
            pos_a = F.normalize(z_a[positive], dim=-1)
            pos_b = F.normalize(z_b[positive], dim=-1)
            logits = pos_a @ pos_b.T / args.temperature
            contrastive = F.cross_entropy(logits, torch.arange(logits.size(0), device=args.device))
        margin = F.relu(cosine[~positive] - args.margin).mean() if (~positive).any() else torch.zeros((), device=args.device)
        total = contrastive + margin + args.distill_weight * distill
        return total, {"contrastive": contrastive.detach().item(),
                       "margin": margin.detach().item(), "distill": distill.detach().item()}

    step = 0
    started = time.time()
    last_log = started
    for epoch in range(args.epochs):
        student.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        batch_losses: list[float] = []
        for start in range(0, len(order), args.batch_size):
            rows = [train_rows[i] for i in order[start : start + args.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss, parts = pair_loss(rows)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            batch_losses.append(float(loss))
            now = time.time()
            if now - last_log >= LOG_EVERY_S:
                elapsed = now - started
                pct = 100.0 * step / total_steps
                eta = elapsed / max(step, 1) * (total_steps - step)
                vram = torch.cuda.memory_allocated() / 2**30 if amp else 0.0
                log(f"[{pct:5.1f}%] step {step}/{total_steps} epoch {epoch} "
                    f"loss {sum(batch_losses[-20:])/min(len(batch_losses), 20):.4f} "
                    f"contrastive {parts['contrastive']:.4f} margin {parts['margin']:.4f} "
                    f"distill {parts['distill']:.4f} VRAM {vram:.2f} GB ETA {eta/60:.1f} min")
                last_log = now

        student.eval()
        if holdout:
            cosines = []
            with torch.no_grad():
                for row in holdout:
                    z_a = encode(student, tokenizer, [row["a"]], args.max_len, args.device, 1, amp)
                    z_b = encode(student, tokenizer, [row["b"]], args.max_len, args.device, 1, amp)
                    cosines.append((float((z_a * z_b).sum()), row["label"]))
            positives = [c for c, label in cosines if label == 1]
            negatives = [c for c, label in cosines if label == 0]
            mean_pos = sum(positives) / len(positives) if positives else 0.0
            mean_neg = sum(negatives) / len(negatives) if negatives else 0.0
            pairs_correct = sum(
                1 for c, label in cosines if (c >= args.threshold) == (label == 1)
            ) / len(cosines)
            log(f"holdout epoch {epoch}: cos+ {mean_pos:.4f} cos- {mean_neg:.4f} "
                f"separation {mean_pos - mean_neg:+.4f} threshold-acc {pairs_correct:.3f}")

    info = export(student, tokenizer, Path(args.out_dir), args.threshold)
    elapsed = time.time() - started
    log(f"exported {info['tensors']} tensors to {args.out_dir} in {elapsed/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
