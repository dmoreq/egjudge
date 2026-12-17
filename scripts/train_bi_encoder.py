#!/usr/bin/env python3
"""Playbook §7 trainer: 10L teacher fine-tune -> BI-6L -> 1,200-step rank self-KD.

Stages, in order, all in one run so the checkpoint is reproducible from a single
command:

1. **Teacher fine-tune** (`--teacher-steps`). The MIT `ettin-encoder-32m`
   initialisation is *not* used zero-shot: it is fine-tuned on the train pairs
   with in-batch InfoNCE over duplicates plus a *bounded* hinge on distinct
   pairs (`--margin-cap`, no unbounded `relu` pull on a mutant-heavy batch).
2. **Block Influence**. For every layer, `BI = 1 - mean cosine(h_in, h_out)` over
   dev tokens. The six lowest-influence layers are dropped, the rest keep their
   original order and their own `layer_types` entry. `teacher.config` is copied,
   never mutated in place.
3. **Rank self-distillation** (`--kd-steps`, default 1200). The student matches
   the teacher's *ranking* over a batch: soft targets are `softmax(teacher_cos / T)`
   and the loss is KL(student || teacher) plus a supervised CE on labels. This
   keeps the teacher metric space instead of collapsing it.

Arms (`--arm`):

| arm | views | header | max_len |
| :--- | :--- | :--- | ---: |
| `opt0` | raw | no | 512 |
| `opt1` | raw (train set includes agent rewrites) | no | 512 |
| `opt2` | raw + alpha-renamed dual view | no | 512 |
| `opt3` | raw | snippet-level 50% full header | 512 |
| `opt4` | raw + alpha-renamed | snippet-level 50% full header | 512 |
| `opt5` | raw | whatever the winning arm used | 1024 |

Export layout matches `eg-judge`: `model.safetensors`, `encoder/config.json`,
`tokenizer/tokenizer.json` (without `"truncation"`), `lazy.json`, `recipe.json`.

Usage (Colab T4):
    python3 scripts/train_bi_encoder.py --arm opt1 --train /content/train.jsonl \
        --dev /content/dev.jsonl --out-dir /content/out/opt1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer
    _IMPORT_ERR: Exception | None = None
except ImportError as exc:  # pragma: no cover - the trainer never runs at runtime
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    save_file = None  # type: ignore[assignment]
    AutoModel = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    _IMPORT_ERR = exc

LOG_EVERY_S = 60
EXPORT_PATTERNS = ("embeddings.", "layers.", "final_norm.")
ARMS = {
    "opt0": {"dual_view": False, "header": False, "max_len": 512},
    "opt1": {"dual_view": False, "header": False, "max_len": 512},
    "opt2": {"dual_view": True, "header": False, "max_len": 512},
    "opt3": {"dual_view": False, "header": True, "max_len": 512},
    "opt4": {"dual_view": True, "header": True, "max_len": 512},
    "opt5": {"dual_view": False, "header": False, "max_len": 1024},
    "v4_multitask_mrl": {"dual_view": False, "header": False, "max_len": 1024, "mrl": True},
}


def log(message: str) -> None:
    print(message, flush=True)


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-6)


def encode(model, tokenizer, texts: list[str], max_len: int, device: str, batch: int,
           amp: bool, amp_dtype=None) -> torch.Tensor:
    outs = []
    model.eval()
    dtype = amp_dtype or torch.float16
    with torch.no_grad():
        for start in range(0, len(texts), batch):
            chunk = texts[start : start + batch]
            tokens = tokenizer(chunk, padding=True, truncation=True, max_length=max_len,
                               return_tensors="pt").to(device)
            with torch.autocast(device_type=device.split(":")[0], dtype=dtype, enabled=amp):
                hidden = model(**tokens).last_hidden_state
            pooled = mean_pool(hidden.float(), tokens["attention_mask"])
            outs.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(outs) if outs else torch.zeros(0, 384)


def load_pairs(path: Path, language: str = "python") -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("language") not in (None, language):
            continue
        rows.append({"a": row["text_a"], "b": row["text_b"], "label": int(row["label"]),
                     "task": row.get("task", "code"),
                     "slice": row.get("slice", ""), "source_id": row.get("source_id", ""),
                     "language": row.get("language", language)})
    return rows


def block_influence(teacher, tokenizer, texts: list[str], max_len: int, device: str) -> list[float]:
    """BI per layer = 1 - mean cosine(input, output) over dev tokens."""
    scores = [0.0] * len(teacher.layers)
    counts = [0] * len(teacher.layers)
    hooks = []

    def make_hook(module, index: int):
        state: dict = {}

        def pre_hook(_module, inputs):
            state["in"] = inputs[0].detach()

        def post_hook(_module, _inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            out = out.detach()
            if state.get("in") is None or out.shape != state["in"].shape:
                return
            cosine = F.cosine_similarity(state["in"].float(), out.float(), dim=-1)
            scores[index] += float(cosine.mean())
            counts[index] += 1

        hooks.append(module.register_forward_pre_hook(pre_hook))
        hooks.append(module.register_forward_hook(post_hook))

    for index, layer in enumerate(teacher.layers):
        make_hook(layer, index)
    try:
        with torch.no_grad():
            for start in range(0, len(texts), 8):
                tokens = tokenizer(texts[start : start + 8], padding=True, truncation=True,
                                   max_length=max_len, return_tensors="pt").to(device)
                teacher(**tokens)
    finally:
        for hook in hooks:
            hook.remove()
    return [1.0 - (scores[i] / counts[i] if counts[i] else 0.0) for i in range(len(scores))]


def select_layers(influence: list[float], keep: int) -> list[int]:
    """Highest-influence layers are kept; the survivors preserve their order."""
    ranked = sorted(range(len(influence)), key=lambda i: influence[i], reverse=True)
    return sorted(ranked[:keep])


def build_student(teacher, keep_indices: list[int]):
    config = deepcopy(teacher.config)
    config.num_hidden_layers = len(keep_indices)
    config.layer_types = [teacher.config.layer_types[i] if getattr(teacher.config, "layer_types", None)
                          else ("full_attention" if i % 3 == 0 else "sliding_attention")
                          for i in keep_indices]
    student = type(teacher)(config)
    teacher_state = teacher.state_dict()
    own = student.state_dict()
    copied, missing = {}, []
    for key, tensor in own.items():
        if not key.startswith(EXPORT_PATTERNS):
            continue
        source_key = key
        if key.startswith("layers."):
            index, rest = key.split(".", 2)[1], key.split(".", 2)[2]
            source_key = f"layers.{keep_indices[int(index)]}.{rest}"
        source = teacher_state.get(source_key)
        if source is not None and source.shape == tensor.shape:
            copied[key] = source
        else:
            missing.append((key, source_key))
    if missing:
        raise SystemExit(f"student tensors without a teacher match: {missing[:5]}")
    student.load_state_dict(copied, strict=False)
    unset = [key for key in own if key.startswith(EXPORT_PATTERNS) and key not in copied]
    if unset:
        raise SystemExit(f"student tensors left uninitialised: {unset[:5]}")
    return student


def alpha_rename(text: str, language: str = "python") -> str:
    """Local-variable rename used for the Opt-2 dual view (deterministic)."""
    if language == "rust":
        import re
        names = {m.group(1) for m in re.finditer(r"\blet\s+(?:mut\s+)?(\w+)", text)}
        brace = text.find("{")
        head = text[:brace] if brace >= 0 else text
        inside = re.search(r"\(([^)]*)\)", head)
        if inside:
            for part in inside.group(1).split(","):
                name = part.partition(":")[0].strip().removeprefix("mut ").strip()
                if name and name not in ("self", "&self", "&mut self"):
                    names.add(name)
        out = text
        for index, name in enumerate(sorted(n for n in names if len(n) > 1)):
            out = re.sub(rf"\b{re.escape(name)}\b", f"v{index}", out)
        return out
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    fn = next((node for node in tree.body if isinstance(node, ast.FunctionDef)), None)
    if fn is None:
        return text
    local = {arg.arg for arg in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local.add(node.id)
    mapping = {name: f"v{index}" for index, name in enumerate(sorted(local)) if len(name) > 1}
    if not mapping:
        return text

    class Renamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name):
            if node.id in mapping:
                node.id = mapping[node.id]
            return node

        def visit_arg(self, node: ast.arg):
            if node.arg in mapping:
                node.arg = mapping[node.arg]
            return node

    renamed = Renamer().visit(tree)
    ast.fix_missing_locations(renamed)
    return ast.unparse(renamed)


def snippet_header(text: str, language: str) -> str:
    """Header used by the Opt-3/Opt-4 arms (imported from the factory)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from language_factory import code_header

    return code_header(text, language)


def export(student, tokenizer, out_dir: Path, threshold: float, source: dict,
           language: str = "python") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = {name: tensor.detach().to(torch.float32).contiguous()
            for name, tensor in student.state_dict().items() if name.startswith(EXPORT_PATTERNS)}
    expected = {"embeddings.tok_embeddings.weight", "embeddings.norm.weight", "final_norm.weight"}
    for index in range(student.config.num_hidden_layers):
        for part in ("attn.Wqkv.weight", "attn.Wo.weight", "mlp.Wi.weight", "mlp.Wo.weight", "mlp_norm.weight"):
            expected.add(f"layers.{index}.{part}")
        if index > 0:
            expected.add(f"layers.{index}.attn_norm.weight")
    missing = sorted(expected - set(keep))
    extra = sorted(set(keep) - expected)
    if missing or extra:
        raise SystemExit(f"export key mismatch: missing={missing[:4]} extra={extra[:4]}")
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

    (out_dir / "lazy.json").write_text(json.dumps({
        "checkpoint": f"engram/{language}-6l",
        "encoder": {},
        "head_layers": 0,
        "pooling": "mean",
        "qtype_noul": 2,
        "temperature": [1.0, 1.0, 1.0],
        "weight_format": "fp32",
        "weight_prefix": "",
    }, indent=2), encoding="utf-8")
    (out_dir / "recipe.json").write_text(json.dumps({"threshold": threshold}), encoding="utf-8")
    (out_dir / "train_meta.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    return {"tensors": len(keep), "layers": student.config.num_hidden_layers}


def main() -> int:
    if _IMPORT_ERR is not None:
        sys.exit(f"train_bi_encoder.py needs torch, safetensors and transformers: {_IMPORT_ERR}")
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="jhu-clsp/ettin-encoder-32m")
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--language", choices=["python", "rust", "typescript"], default="python")
    parser.add_argument("--arm", choices=sorted(ARMS), default="opt0")
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--teacher-steps", type=int, default=800)
    parser.add_argument("--kd-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encode-batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--kd-lr", type=float, default=3e-5)
    parser.add_argument("--max-len", type=int, default=0, help="override the arm's max_len")
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--kd-temperature", type=float, default=0.1)
    parser.add_argument("--distill-weight", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--margin-cap", type=float, default=0.35,
                        help="hard ceiling of the distinct-pair hinge; keeps mutant batches from dominating")
    parser.add_argument("--header-dropout", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bf16", action="store_true", help="use bfloat16 autocast on Ampere+ GPUs")
    parser.add_argument("--device", default="cuda" if (torch and torch.cuda.is_available()) else "cpu")
    args = parser.parse_args()

    arm = ARMS[args.arm]
    max_len = args.max_len or arm["max_len"]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    amp = args.device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (amp and args.bf16) else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModel.from_pretrained(args.teacher, dtype=torch.float32).to(args.device).eval()
    log(f"teacher init {args.teacher}: {sum(p.numel() for p in teacher.parameters())/1e6:.1f}M, "
        f"{teacher.config.num_hidden_layers}L, hidden {teacher.config.hidden_size}")

    pairs = load_pairs(Path(args.train), language=args.language)
    random.shuffle(pairs)
    holdout_n = max(1, int(len(pairs) * args.holdout))
    holdout, train_rows = pairs[:holdout_n], pairs[holdout_n:]
    dev_rows = load_pairs(Path(args.dev), language=args.language) if args.dev else []
    log(f"arm={args.arm} max_len={max_len} train={len(train_rows)} holdout={len(holdout)} "
        f"dev={len(dev_rows)} positives={sum(r['label'] for r in train_rows)}")

    if arm.get("mrl"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_mrl import run_mrl_training

        return run_mrl_training(
            args, teacher, tokenizer, train_rows, holdout, dev_rows,
            max_len, amp, amp_dtype, block_influence, select_layers, build_student, encode,
        )

    def view(texts: list[str], language: str) -> list[str]:
        """Apply the arm's serving-time prefix (Opt-3/Opt-4 header dropout)."""
        out = []
        for text in texts:
            if arm["header"] and random.random() < args.header_dropout:
                out.append(snippet_header(text, language) + "\n" + text)
            else:
                out.append(text)
        return out

    def pair_batch(rows: list[dict]) -> tuple[list[str], list[str], torch.Tensor]:
        left = view([r["a"] for r in rows], rows[0]["language"])
        right = view([r["b"] for r in rows], rows[0]["language"])
        labels = torch.tensor([r["label"] for r in rows], device=args.device)
        return left, right, labels

    def encode_batch(model, texts: list[str]) -> torch.Tensor:
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=max_len,
                           return_tensors="pt").to(args.device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
            hidden = model(**tokens).last_hidden_state
        return F.normalize(mean_pool(hidden.float(), tokens["attention_mask"]), dim=-1)

    def bounded_hinge(cosine: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        distinct = labels == 0
        if not distinct.any():
            return torch.zeros((), device=args.device)
        penalty = F.relu(cosine[distinct] - args.margin)
        # The ceiling stops a batch that is mostly mutants from dominating the loss.
        return penalty.clamp(max=args.margin_cap).mean()

    def train_stage(model, steps: int, lr: float, stage: str, soft_targets: bool) -> None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * max(0.1, 1 - s / max(1, steps))
        )
        scaler = torch.amp.GradScaler("cuda", enabled=amp and not args.bf16)
        model.train()
        order = list(range(len(train_rows)))
        cursor, step = 0, 0
        started = time.time()
        last_log = started
        recent: list[float] = []
        while step < steps:
            if cursor + args.batch_size > len(order):
                random.shuffle(order)
                cursor = 0
            rows = [train_rows[i] for i in order[cursor : cursor + args.batch_size]]
            cursor += args.batch_size
            left, right, labels = pair_batch(rows)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
                za = encode_batch(model, left)
                zb = encode_batch(model, right)
                cosine = (za * zb).sum(dim=-1)
                positive = labels == 1
                contrastive = torch.zeros((), device=args.device)
                if positive.sum() > 1:
                    logits = F.normalize(za[positive], dim=-1) @ F.normalize(zb[positive], dim=-1).T
                    contrastive = F.cross_entropy(logits / args.temperature,
                                                  torch.arange(logits.size(0), device=args.device))
                loss = contrastive + bounded_hinge(cosine, labels)
                if arm["dual_view"]:
                    # Alpha-rename on raw code before any header prefix so ast.parse never fails.
                    renamed = [alpha_rename(r["a"], r["language"]) for r in rows]
                    zr = encode_batch(model, renamed)
                    loss = loss + (1.0 - (za * zr).sum(dim=-1)).mean()
                if soft_targets:
                    soft = soft_batch(rows)
                    if soft is not None:
                        logits = cosine / args.kd_temperature
                        loss = loss + F.kl_div(F.log_softmax(logits, dim=-1), soft, reduction="batchmean")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # A skipped optimizer step (inf/nan gradients) must not advance the
            # schedule either, so the LR only moves when the step really happened.
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            step += 1
            recent.append(loss.detach().item())
            now = time.time()
            if now - last_log >= LOG_EVERY_S:
                elapsed = now - started
                eta = elapsed / step * (steps - step)
                vram = torch.cuda.memory_allocated() / 2**30 if amp else 0.0
                log(f"[{stage} {100.0*step/steps:5.1f}%] step {step}/{steps} "
                    f"loss {sum(recent[-20:])/min(len(recent),20):.4f} VRAM {vram:.2f} GB "
                    f"ETA {eta/60:.1f} min")
                last_log = now

    # Stage 1: teacher fine-tune (the initialisation is used, not trusted).
    train_stage(teacher, args.teacher_steps, args.lr, "teacher", soft_targets=False)

    # Stage 2: Block Influence on dev (or holdout when no dev file is given).
    probe_rows = dev_rows or holdout
    probe_texts = [r["a"] for r in probe_rows][:64] or [r["a"] for r in holdout][:64]
    influence = block_influence(teacher, tokenizer, probe_texts, max_len, args.device)
    keep_indices = select_layers(influence, args.layers)
    log("block influence: " + ", ".join(f"L{i}={v:.3f}" for i, v in enumerate(influence)))
    log(f"kept layers {keep_indices} (dropped {sorted(set(range(len(influence))) - set(keep_indices))})")

    # Stage 3: BI-6L student, then rank self-distillation against the teacher.
    student = build_student(teacher, keep_indices).to(args.device)
    log(f"student {len(keep_indices)}L: {sum(p.numel() for p in student.parameters() if p.requires_grad)/1e6:.1f}M params")

    cached: dict[str, torch.Tensor] = {}

    def teacher_embed(texts: list[str]) -> torch.Tensor:
        missing = [t for t in texts if t not in cached]
        for start in range(0, len(missing), args.encode_batch):
            chunk = missing[start : start + args.encode_batch]
            vectors = encode(teacher, tokenizer, chunk, max_len, args.device, args.encode_batch, amp, amp_dtype)
            for text, vector in zip(chunk, vectors):
                cached[text] = vector
        return torch.stack([cached[t] for t in texts]).to(args.device)

    def soft_batch(rows: list[dict]):
        left = [r["a"] for r in rows]
        right = [r["b"] for r in rows]
        with torch.no_grad():
            t_left = teacher_embed(left)
            t_right = teacher_embed(right)
            logits = (t_left * t_right).sum(dim=-1) / args.kd_temperature
        return F.softmax(logits, dim=-1)

    train_stage(student, args.kd_steps, args.kd_lr, "rank-kd", soft_targets=True)

    # Holdout separation report before export.
    student.eval()
    if holdout:
        cosines = []
        for row in holdout:
            za = encode(student, tokenizer, view([row["a"]], row["language"]), max_len, args.device, 1, amp, amp_dtype)
            zb = encode(student, tokenizer, view([row["b"]], row["language"]), max_len, args.device, 1, amp, amp_dtype)
            cosines.append((float((za * zb).sum()), row["label"]))
        positives = [c for c, label in cosines if label == 1]
        negatives = [c for c, label in cosines if label == 0]
        mean_pos = sum(positives) / len(positives) if positives else 0.0
        mean_neg = sum(negatives) / len(negatives) if negatives else 0.0
        accuracy = sum(1 for c, label in cosines if (c >= args.threshold) == (label == 1)) / len(cosines)
        log(f"holdout: cos+ {mean_pos:.4f} cos- {mean_neg:.4f} separation {mean_pos - mean_neg:+.4f} "
            f"threshold-acc {accuracy:.3f}")

    meta = {
        "arm": args.arm,
        "keep_indices": keep_indices,
        "block_influence": [round(v, 5) for v in influence],
        "teacher_steps": args.teacher_steps,
        "kd_steps": args.kd_steps,
        "max_len": max_len,
        "dual_view": arm["dual_view"],
        "header": arm["header"],
        "header_dropout": args.header_dropout if arm["header"] else 0.0,
        "margin_cap": args.margin_cap,
        "seed": args.seed,
    }
    info = export(student, tokenizer, Path(args.out_dir), args.threshold, meta, language=args.language)
    log(f"exported {info['tensors']} tensors to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
