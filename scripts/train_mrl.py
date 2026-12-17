#!/usr/bin/env python3
"""Multi-task Matryoshka (384d + 128d) training and export helpers for v4.

Imported by `train_bi_encoder.py` when `--arm v4_multitask_mrl` is selected.
Supports:
- Task-aware prefixing (`code`, `nl_code`, `nl_memory`)
- Group-by-task InfoNCE + bounded hinge at both 384d and 128d (`0.65 / 0.35`)
- Matryoshka Rank Self-Distillation (KL-divergence at 384d and 128d)
- Micro-batched gradient accumulation so `max_len=1024` fits cleanly on T4 (16 GB)
- Flushed 60-second telemetry (`step`, `%`, `ETA`, `loss_384`, `loss_128`, `VRAM`, `RAM`)
"""

from __future__ import annotations

import json
import random
import time
from copy import deepcopy
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
except ImportError:  # pragma: no cover - local CPU tests may lack torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    save_file = None  # type: ignore[assignment]

LOG_EVERY_S = 60
MRL_DIMS = ((384, 0.65), (128, 0.35))
EXPORT_PATTERNS = ("embeddings.", "layers.", "final_norm.")
TASK_PREFIXES = {"code": "", "query": "query: ", "memory": "memory: "}


def apply_task_prefix(task: str, text_a: str, text_b: str) -> tuple[str, str]:
    """Apply serving-time task prefixes to a training/eval pair."""
    if task == "nl_code":
        return f"query: {text_a}", text_b
    if task == "nl_memory":
        return f"query: {text_a}", f"memory: {text_b}"
    return text_a, text_b


def _host_ram_pct() -> float:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0.0
    vals: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable"):
            vals[parts[0].rstrip(":")] = int(parts[1])
    total = vals.get("MemTotal", 0)
    avail = vals.get("MemAvailable", 0)
    return 100.0 * (total - avail) / total if total > 0 else 0.0


def _mean_pool(hidden, mask):
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-6)


def _encode_batch(model, tokenizer, texts: list[str], max_len: int, device: str, amp: bool, amp_dtype):
    tokens = tokenizer(
        texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
    ).to(device)
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
        hidden = model(**tokens).last_hidden_state
    return _mean_pool(hidden.float(), tokens["attention_mask"])


def _dim_loss(
    za, zb, labels, tasks: list[str], dim: int, args, teacher_vecs: tuple | None
):
    za_d = F.normalize(za[:, :dim], dim=-1)
    zb_d = F.normalize(zb[:, :dim], dim=-1)
    cosine = (za_d * zb_d).sum(dim=-1)

    # Group-by-task symmetric InfoNCE over positive pairs
    contrastive = torch.zeros((), device=za.device)
    n_groups = 0
    for tname in ("code", "nl_code", "nl_memory"):
        mask = torch.tensor(
            [t == tname and int(lb) == 1 for t, lb in zip(tasks, labels.tolist())],
            device=za.device,
            dtype=torch.bool,
        )
        if mask.sum() > 1:
            logits = (za_d[mask] @ zb_d[mask].T) / args.temperature
            targets = torch.arange(logits.size(0), device=za.device)
            contrastive = contrastive + 0.5 * (
                F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)
            )
            n_groups += 1
    if n_groups > 0:
        contrastive = contrastive / n_groups

    distinct = labels == 0
    hinge = torch.zeros((), device=za.device)
    if distinct.any():
        hinge = F.relu(cosine[distinct] - args.margin).clamp(max=args.margin_cap).mean()
    loss = contrastive + hinge

    if teacher_vecs is not None:
        tl, tr = teacher_vecs
        tl_d = F.normalize(tl[:, :dim], dim=-1)
        tr_d = F.normalize(tr[:, :dim], dim=-1)
        t_logits = (tl_d * tr_d).sum(dim=-1) / args.kd_temperature
        soft = F.softmax(t_logits, dim=-1)
        s_logits = cosine / args.kd_temperature
        kd = F.kl_div(F.log_softmax(s_logits, dim=-1), soft, reduction="batchmean")
        loss = loss + args.distill_weight * kd
    return loss


def _train_mrl_stage(
    model,
    tokenizer,
    train_rows: list[dict],
    steps: int,
    lr: float,
    max_len: int,
    amp: bool,
    amp_dtype,
    args,
    stage: str,
    teacher_embed_fn=None,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * max(0.1, 1.0 - s / max(1, steps)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp and not args.bf16)
    model.train()
    order = list(range(len(train_rows)))
    cursor = 0
    micro = min(16, args.batch_size)
    accum = max(1, (args.batch_size + micro - 1) // micro)

    started = time.time()
    last_log = started
    recent_384: list[float] = []
    recent_128: list[float] = []

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_l384 = 0.0
        step_l128 = 0.0
        for _ in range(accum):
            if cursor + micro > len(order):
                random.shuffle(order)
                cursor = 0
            rows = [train_rows[i] for i in order[cursor : cursor + micro]]
            cursor += micro

            prefixed = [apply_task_prefix(r.get("task", "code"), r["a"], r["b"]) for r in rows]
            left = [p[0] for p in prefixed]
            right = [p[1] for p in prefixed]
            tasks = [r.get("task", "code") for r in rows]
            labels = torch.tensor([r["label"] for r in rows], device=args.device)

            t_vecs = None
            if teacher_embed_fn is not None:
                with torch.no_grad():
                    t_vecs = (teacher_embed_fn(left), teacher_embed_fn(right))

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
                za = _encode_batch(model, tokenizer, left, max_len, args.device, amp, amp_dtype)
                zb = _encode_batch(model, tokenizer, right, max_len, args.device, amp, amp_dtype)
                l384 = _dim_loss(za, zb, labels, tasks, 384, args, t_vecs)
                l128 = _dim_loss(za, zb, labels, tasks, 128, args, t_vecs)
                loss = (0.65 * l384 + 0.35 * l128) / accum

            scaler.scale(loss).backward()
            step_l384 += float(l384.detach().item()) / accum
            step_l128 += float(l128.detach().item()) / accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            scheduler.step()

        recent_384.append(step_l384)
        recent_128.append(step_l128)
        now = time.time()
        if now - last_log >= LOG_EVERY_S or step == steps:
            elapsed = now - started
            eta = elapsed / step * (steps - step)
            vram = torch.cuda.memory_allocated() / (1024**3) if amp else 0.0
            ram = _host_ram_pct()
            l384_avg = sum(recent_384[-20:]) / min(len(recent_384), 20)
            l128_avg = sum(recent_128[-20:]) / min(len(recent_128), 20)
            print(
                f"[{stage} {100.0 * step / steps:5.1f}%] step {step}/{steps} "
                f"loss_384={l384_avg:.4f} loss_128={l128_avg:.4f} "
                f"VRAM={vram:.2f}GB RAM={ram:.1f}% ETA={eta / 60:.1f}min",
                flush=True,
            )
            last_log = now


def _export_v4(student, tokenizer, out_dir: Path, threshold: float, meta: dict, language: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    keep: dict[str, torch.Tensor] = {}
    for raw_name, tensor in student.state_dict().items():
        name = raw_name[6:] if raw_name.startswith("model.") else raw_name
        if name.startswith(EXPORT_PATTERNS):
            keep[name] = tensor.detach().to(torch.float32).contiguous()

    expected = {"embeddings.tok_embeddings.weight", "embeddings.norm.weight", "final_norm.weight"}
    for index in range(student.config.num_hidden_layers):
        for part in ("attn.Wqkv.weight", "attn.Wo.weight", "mlp.Wi.weight", "mlp.Wo.weight", "mlp_norm.weight"):
            expected.add(f"layers.{index}.{part}")
        if index > 0:
            expected.add(f"layers.{index}.attn_norm.weight")
    missing = sorted(expected - set(keep))
    extra = sorted(set(keep) - expected)
    if missing or extra:
        raise SystemExit(f"v4 export key mismatch: missing={missing[:4]} extra={extra[:4]}")
    save_file(keep, str(out_dir / "model.safetensors"))

    config = deepcopy(student.config).to_dict()
    config["architectures"] = ["ModernBertForMaskedLM"]
    (out_dir / "encoder").mkdir(exist_ok=True)
    (out_dir / "encoder" / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    (out_dir / "tokenizer").mkdir(exist_ok=True)
    tokenizer.backend_tokenizer.save(str(out_dir / "tokenizer" / "tokenizer.json"))
    blob = json.loads((out_dir / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"))
    blob.pop("truncation", None)
    (out_dir / "tokenizer" / "tokenizer.json").write_text(json.dumps(blob), encoding="utf-8")

    (out_dir / "lazy.json").write_text(
        json.dumps(
            {
                "checkpoint": f"engram/{language}-6l-v4",
                "encoder": {},
                "head_layers": 0,
                "matryoshka_dims": [128, 384],
                "pooling": "mean",
                "qtype_noul": 2,
                "task_prefixes": TASK_PREFIXES,
                "temperature": [1.0, 1.0, 1.0],
                "weight_format": "fp32",
                "weight_prefix": "",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "recipe.json").write_text(json.dumps({"threshold": threshold}), encoding="utf-8")
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"tensors": len(keep), "layers": student.config.num_hidden_layers}


def run_mrl_training(
    args,
    teacher,
    tokenizer,
    train_rows: list[dict],
    holdout: list[dict],
    dev_rows: list[dict],
    max_len: int,
    amp: bool,
    amp_dtype,
    block_influence_fn,
    select_layers_fn,
    build_student_fn,
    encode_fn,
) -> int:
    """Run full 3-stage v4 multi-task Matryoshka training and export."""
    _train_mrl_stage(
        teacher, tokenizer, train_rows, args.teacher_steps, args.lr,
        max_len, amp, amp_dtype, args, "teacher-mrl", teacher_embed_fn=None,
    )

    probe_rows = dev_rows or holdout
    probe_texts = [r["a"] for r in probe_rows][:64]
    influence = block_influence_fn(teacher, tokenizer, probe_texts, max_len, args.device)
    keep_indices = select_layers_fn(influence, args.layers)
    print("block influence: " + ", ".join(f"L{i}={v:.3f}" for i, v in enumerate(influence)), flush=True)
    print(f"kept layers {keep_indices}", flush=True)

    student = build_student_fn(teacher, keep_indices).to(args.device)
    cached: dict[str, torch.Tensor] = {}

    def teacher_embed(texts: list[str]) -> torch.Tensor:
        missing = [t for t in texts if t not in cached]
        for start in range(0, len(missing), args.encode_batch):
            chunk = missing[start : start + args.encode_batch]
            vectors = encode_fn(teacher, tokenizer, chunk, max_len, args.device, args.encode_batch, amp, amp_dtype)
            for text, vector in zip(chunk, vectors):
                cached[text] = vector
        return torch.stack([cached[t] for t in texts]).to(args.device)

    _train_mrl_stage(
        student, tokenizer, train_rows, args.kd_steps, args.kd_lr,
        max_len, amp, amp_dtype, args, "rank-kd-mrl", teacher_embed_fn=teacher_embed,
    )

    student.eval()
    if holdout:
        cosines = []
        for row in holdout[:200]:
            pa, pb = apply_task_prefix(row.get("task", "code"), row["a"], row["b"])
            za = encode_fn(student, tokenizer, [pa], max_len, args.device, 1, amp, amp_dtype)
            zb = encode_fn(student, tokenizer, [pb], max_len, args.device, 1, amp, amp_dtype)
            cosines.append((float((za * zb).sum()), row["label"]))
        pos = [c for c, lb in cosines if lb == 1]
        neg = [c for c, lb in cosines if lb == 0]
        mp = sum(pos) / len(pos) if pos else 0.0
        mn = sum(neg) / len(neg) if neg else 0.0
        print(f"holdout(sample={len(cosines)}): cos+ {mp:.4f} cos- {mn:.4f} sep {mp - mn:+.4f}", flush=True)

    meta = {
        "arm": args.arm,
        "language": args.language,
        "keep_indices": keep_indices,
        "block_influence": [round(v, 5) for v in influence],
        "teacher_steps": args.teacher_steps,
        "kd_steps": args.kd_steps,
        "max_len": max_len,
        "matryoshka_dims": [128, 384],
        "task_prefixes": TASK_PREFIXES,
        "seed": args.seed,
    }
    info = _export_v4(student, tokenizer, Path(args.out_dir), args.threshold, meta, args.language)
    print(f"exported v4 {info['tensors']} tensors to {args.out_dir}", flush=True)
    return 0
