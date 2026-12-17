#!/usr/bin/env python3
"""Phase 2 v4 evaluation harness:
1. Cold (--no-cache) vs Warm per-pair latency (via `serve --warmup`) + Peak RSS on Track A (Metal & CPU).
2. 3-arm ablation (A0 P1, A1 Hybrid-SingleSite, A2 Hybrid-Structural) with paired McNemar + Holm-Bonferroni p-values.
   (A3_late_interaction was ablated and pruned under the YAGNI gate: +0.0 pp on s4_structural, -1.54 pp on Track A Python S1.)
3. Zero-shot v3 retrieval baselines (BM25, Dense 384d/128d, RRF) on NL->Code and NL->Memory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BIN = ROOT / "target" / "release" / "eg-judge"
sys.path.insert(0, str(ROOT / "bench" / "scripts"))

from analyze_results import confusion, mcnemar, percentile, roc_auc  # noqa: E402
from holm_adjust import holm  # noqa: E402


def _models_dir(model_arg: str | None = None) -> Path:
    if model_arg:
        return Path(model_arg)
    env_dir = os.environ.get("EG_ENGRAM_MODELS")
    return Path(env_dir) if env_dir else Path.home() / ".engram" / "judge" / "models"


def _checkpoint_meta(model_arg: str | None = None) -> dict[str, dict]:
    mdir = _models_dir(model_arg)
    idx_path = mdir / "index.json"
    meta: dict[str, dict] = {}
    if not idx_path.is_file():
        return meta
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    for lang, entry in idx.get("languages", {}).items():
        ckpt = entry.get("checkpoint", "")
        rel_dir = entry.get("dir", "")
        cdir = mdir / rel_dir if rel_dir else Path("")
        size_bytes = sum(p.stat().st_size for p in cdir.rglob("*") if p.is_file()) if rel_dir and cdir.is_dir() else 0
        meta[lang] = {
            "checkpoint": ckpt,
            "threshold": entry.get("threshold"),
            "disk_size_mb": round(size_bytes / (1024 * 1024), 2),
        }
    return meta


def _parse_rss_mb(stderr: str) -> float | None:
    m = re.search(r"(\d+)\s+maximum resident set size", stderr)
    return round(int(m.group(1)) / (1024 * 1024), 1) if m else None


def _run_similarity(lang: str, rows: list[dict], flags: list[str], device: str = "metal", model_dir: str | None = None) -> tuple[list[dict], float | None, float]:
    payload = "\n".join(json.dumps({"text_a": r["text_a"], "text_b": r["text_b"]}) for r in rows) + "\n"
    m_flags = ["--model", model_dir] if model_dir else []
    cmd = ["/usr/bin/time", "-l", str(BIN), "similarity", "--stdin", "--language", lang, "--device", device] + m_flags + flags
    proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, check=True)
    verdicts = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(verdicts) == len(rows), f"{len(verdicts)} != {len(rows)}"
    batch_wall_ms = float(verdicts[0]["latency_ms"]) if verdicts else 0.0
    ms_per_pair = round(batch_wall_ms / max(1, len(rows)), 2)
    return verdicts, _parse_rss_mb(proc.stderr), ms_per_pair


def _run_serve_pairs(lang: str, rows: list[dict], flags: list[str], device: str = "metal", model_dir: str | None = None) -> tuple[list[dict], float | None]:
    payload = "\n".join(json.dumps({"language": lang, "text_a": r["text_a"], "text_b": r["text_b"]}) for r in rows) + "\n"
    m_flags = ["--model", model_dir] if model_dir else []
    cmd = ["/usr/bin/time", "-l", str(BIN), "serve", "--warmup", "--language", lang, "--device", device] + m_flags + flags
    proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, check=True)
    verdicts = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(verdicts) == len(rows), f"{len(verdicts)} != {len(rows)}"
    return verdicts, _parse_rss_mb(proc.stderr)


def _slice_metrics(rows: list[dict], verdicts: list[dict], per_pair_latency: bool = False) -> dict[str, dict]:
    by_slice: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for r, v in zip(rows, verdicts):
        by_slice[r["slice"]].append((r, v))
    out = {}
    for sname, pairs in sorted(by_slice.items()):
        fake_rows = [{"pair_id": r["pair_id"], "decision": v["decision"], "score": v["similarity"]} for r, v in pairs]
        labels = {r["pair_id"]: r for r, _ in pairs}
        conf = confusion(fake_rows, labels)
        auc = roc_auc([float(v["similarity"]) for _, v in pairs], [int(r["label"]) for r, _ in pairs])
        entry: dict[str, object] = {
            "n": len(pairs),
            "f1": round(conf["f1"], 4),
            "auc": round(auc, 4) if auc is not None else None,
            "precision": round(conf["precision"], 4),
            "recall": round(conf["recall"], 4),
        }
        if per_pair_latency:
            lats = [float(v["latency_ms"]) for _, v in pairs]
            entry["p50_ms_per_pair"] = round(percentile(lats, 50) or 0.0, 2)
            entry["p95_ms_per_pair"] = round(percentile(lats, 95) or 0.0, 2)
        out[sname] = entry
    return out


def _mcnemar_pair(rows: list[dict], v_base: list[dict], v_cand: list[dict]) -> tuple[int, int, float]:
    ra = [{"pair_id": r["pair_id"], "decision": v["decision"]} for r, v in zip(rows, v_base)]
    rb = [{"pair_id": r["pair_id"], "decision": v["decision"]} for r, v in zip(rows, v_cand)]
    labels = {r["pair_id"]: r for r in rows}
    res = mcnemar(ra, rb, labels)
    return int(res.get("only_b", 0)), int(res.get("only_a", 0)), float(res.get("p", 1.0))


def _split_tokens(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [t for t in re.findall(r"[a-zA-Z0-9_]+", text.lower()) for t in t.split("_") if t]


def _bm25_rank(query: str, corpus_toks: list[list[str]], idf: dict[str, float], avgdl: float) -> list[tuple[int, float]]:
    q_toks = _split_tokens(query)
    k1, b = 1.5, 0.75
    scored = []
    for idx, doc_toks in enumerate(corpus_toks):
        tf = Counter(doc_toks)
        dl = len(doc_toks) or 1
        score = 0.0
        for t in q_toks:
            if t not in tf:
                continue
            f = tf[t]
            score += idf.get(t, 0.0) * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        scored.append((idx, score))
    scored.sort(key=lambda x: -x[1])
    return scored


def _embed_texts(lang: str, texts: list[str], task: str = "code", model_dir: str | None = None) -> list[list[float]]:
    out = []
    m_flags = ["--model", model_dir] if model_dir else []
    base_cmd = [str(BIN), "embed", "--stdin", "--language", lang, "--task", task] + m_flags
    # Batch in chunks under 1 MiB
    chunk: list[str] = []
    chunk_bytes = 0
    for t in texts:
        line = json.dumps({"text": t}) + "\n"
        if chunk and chunk_bytes + len(line.encode("utf-8")) > 700_000:
            proc = subprocess.run(base_cmd, input="".join(chunk), capture_output=True, text=True, check=True)
            out.extend(json.loads(line)["embedding"] for line in proc.stdout.splitlines() if line.strip())
            chunk = []
            chunk_bytes = 0
        chunk.append(line)
        chunk_bytes += len(line.encode("utf-8"))
    if chunk:
        proc = subprocess.run(base_cmd, input="".join(chunk), capture_output=True, text=True, check=True)
        out.extend(json.loads(line)["embedding"] for line in proc.stdout.splitlines() if line.strip())
    return out


def _trunc_renorm(vec: list[float], dim: int) -> list[float]:
    s = vec[:dim]
    n = math.sqrt(sum(x * x for x in s)) or 1e-12
    return [x / n for x in s]


def _build_bm25_index(corpus: list[dict]) -> tuple[list[list[str]], dict[str, float], float]:
    corpus_toks = [_split_tokens(d["text"]) for d in corpus]
    df: Counter[str] = Counter()
    for toks in corpus_toks:
        df.update(set(toks))
    n_docs = len(corpus)
    idf = {t: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    avgdl = sum(len(t) for t in corpus_toks) / max(1, n_docs)
    return corpus_toks, idf, avgdl


def _embed_by_language(
    items: list[dict], text_key: str, default_lang: str, task: str = "code", model_dir: str | None = None
) -> list[list[float]]:
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for i, item in enumerate(items):
        grouped[item.get("language", default_lang)].append((i, item[text_key]))
    out: list[list[float]] = [[] for _ in items]
    for lang, batch in grouped.items():
        vecs = _embed_texts(lang, [t for _, t in batch], task=task, model_dir=model_dir)
        for (i, _), v in zip(batch, vecs):
            out[i] = v
    return out


def _rrf_fuse(lex_list: list[tuple[int, float]], dense_list: list[tuple[int, float]], k: float = 60.0) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for r_i, (di, sc) in enumerate(lex_list):
        if sc > 0.0:
            scores[di] += 1.0 / (k + r_i + 1.0)
    for r_i, (di, _) in enumerate(dense_list):
        scores[di] += 1.0 / (k + r_i + 1.0)
    return [di for di, _ in sorted(scores.items(), key=lambda x: -x[1])]


def _score_ranking(order: list[int], rel: set[int]) -> tuple[float, float, float, float]:
    top10, top5 = order[:10], order[:5]
    mrr = next((1.0 / r for r, di in enumerate(top10, 1) if di in rel), 0.0)
    dcg = sum(1.0 / math.log2(r + 1.0) for r, di in enumerate(top10, 1) if di in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(len(rel), 10) + 1))
    r5 = len(set(top5) & rel) / max(1, len(rel))
    return mrr, (dcg / idcg if idcg else 0.0), r5, (1.0 if not order else 0.0)


def _eval_retrieval(path: Path, default_lang: str, corpus_task: str = "code", model_dir: str | None = None) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    queries, corpus = data["queries"], data["corpus"]
    doc_idx = {d["doc_id"]: i for i, d in enumerate(corpus)}
    corpus_toks, idf, avgdl = _build_bm25_index(corpus)
    doc_vecs_384 = _embed_by_language(corpus, "text", default_lang, task=corpus_task, model_dir=model_dir)
    q_vecs_384 = _embed_by_language(queries, "query", default_lang, task="query", model_dir=model_dir)
    doc_vecs_128 = [_trunc_renorm(v, 128) for v in doc_vecs_384]

    arms = ("bm25", "dense_384", "dense_128", "rrf_384", "rrf_128")
    agg: dict[str, dict[str, list[float]]] = {a: {"mrr10": [], "ndcg10": [], "r5": [], "zero_hit": []} for a in arms}
    n_docs = len(corpus)

    for qi, q in enumerate(queries):
        rel = {doc_idx[r] for r in q["relevant_ids"]}
        bm25_ranked = _bm25_rank(q["query"], corpus_toks, idf, avgdl)
        qv384 = q_vecs_384[qi]
        qv128 = _trunc_renorm(qv384, 128)
        d384 = sorted(((i, sum(a * b for a, b in zip(qv384, doc_vecs_384[i]))) for i in range(n_docs)), key=lambda x: -x[1])
        d128 = sorted(((i, sum(a * b for a, b in zip(qv128, doc_vecs_128[i]))) for i in range(n_docs)), key=lambda x: -x[1])
        rankings = {
            "bm25": [i for i, s in bm25_ranked if s > 0.0],
            "dense_384": [i for i, _ in d384],
            "dense_128": [i for i, _ in d128],
            "rrf_384": _rrf_fuse(bm25_ranked, d384),
            "rrf_128": _rrf_fuse(bm25_ranked, d128),
        }
        for arm, order in rankings.items():
            mrr, ndcg, r5, zh = _score_ranking(order, rel)
            agg[arm]["mrr10"].append(mrr)
            agg[arm]["ndcg10"].append(ndcg)
            agg[arm]["r5"].append(r5)
            agg[arm]["zero_hit"].append(zh)

    nq = len(queries)
    return {
        arm: {
            "n_queries": nq,
            "mrr10": round(sum(v["mrr10"]) / nq, 4),
            "ndcg10": round(sum(v["ndcg10"]) / nq, 4),
            "recall5": round(sum(v["r5"]) / nq, 4),
            "zero_hit_rate": round(sum(v["zero_hit"]) / nq, 4),
        }
        for arm, v in agg.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2/3 v4 evaluation harness")
    parser.add_argument("--model", default=None, help="Override model registry directory")
    parser.add_argument("--out", default=str(HERE / "v3_baseline_summary.json"), help="Output summary JSON path")
    args = parser.parse_args()
    model_dir: str | None = args.model

    datasets = [
        ("track_a_python", "python", ROOT / "bench" / "datasets" / "python_all.jsonl"),
        ("track_a_rust", "rust", ROOT / "bench" / "datasets" / "rust_all.jsonl"),
        ("s4_structural_python", "python", HERE / "datasets" / "s4_structural_python.jsonl"),
        ("s4_structural_rust", "rust", HERE / "datasets" / "s4_structural_rust.jsonl"),
        ("long_context_python", "python", HERE / "datasets" / "long_context_python.jsonl"),
        ("long_context_rust", "rust", HERE / "datasets" / "long_context_rust.jsonl"),
        ("js_mjs", "typescript", HERE / "datasets" / "js_mjs_all.jsonl"),
        ("ts", "typescript", HERE / "datasets" / "ts_all.jsonl"),
    ]
    arms = {
        "A0_p1": {"flags": ["--no-veto", "--no-cache"], "veto_mode": "off"},
        "A1_single_site": {"flags": ["--veto-mode", "single-site", "--no-cache"], "veto_mode": "single-site"},
        "A2_structural": {"flags": ["--veto-mode", "structural", "--no-cache"], "veto_mode": "structural"},
    }
    ckpt_meta = _checkpoint_meta(model_dir)

    ablation: dict[str, dict] = {}
    raw_verdicts: dict[tuple[str, str], list[dict]] = {}
    loaded_rows: dict[str, list[dict]] = {}

    for dname, lang, path in datasets:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        loaded_rows[dname] = rows
        ablation[dname] = {}
        cmeta = ckpt_meta.get(lang, {})
        for aname, cfg in arms.items():
            verdicts, rss, ms_per_pair = _run_similarity(lang, rows, cfg["flags"], device="metal", model_dir=model_dir)
            raw_verdicts[(dname, aname)] = verdicts
            ablation[dname][aname] = {
                "protocol": {
                    "language": lang,
                    "checkpoint": cmeta.get("checkpoint"),
                    "threshold": cmeta.get("threshold"),
                    "veto_mode": cfg["veto_mode"],
                    "cache": "off (--no-cache)",
                    "device": "metal",
                    "mode": "similarity --stdin",
                },
                "disk_size_mb": cmeta.get("disk_size_mb"),
                "peak_rss_mb": rss,
                "ms_per_pair": ms_per_pair,
                "slices": _slice_metrics(rows, verdicts, per_pair_latency=False),
            }

    # True per-pair Cold (--no-cache) vs Warm measurement via `serve --warmup` on Track A (Metal & CPU)
    cold_vs_warm = {}
    for dname, lang, _ in datasets[:2]:
        rows = loaded_rows[dname]
        cmeta = ckpt_meta.get(lang, {})
        cold_vs_warm[dname] = {}
        for dev in ("metal", "cpu"):
            vc, rss_c = _run_serve_pairs(lang, rows, ["--veto-mode", "single-site", "--no-cache"], device=dev, model_dir=model_dir)
            vw, rss_w = _run_serve_pairs(lang, rows, ["--veto-mode", "single-site"], device=dev, model_dir=model_dir)
            cold_vs_warm[dname][dev] = {
                "protocol": {
                    "language": lang,
                    "checkpoint": cmeta.get("checkpoint"),
                    "threshold": cmeta.get("threshold"),
                    "veto_mode": "single-site",
                    "device": dev,
                    "mode": "serve --warmup (per-pair NDJSON)",
                },
                "disk_size_mb": cmeta.get("disk_size_mb"),
                "cold": {"peak_rss_mb": rss_c, "slices": _slice_metrics(rows, vc, per_pair_latency=True)},
                "warm": {"peak_rss_mb": rss_w, "slices": _slice_metrics(rows, vw, per_pair_latency=True)},
            }

    # Paired McNemar + Holm-Bonferroni tests: A2 vs A1
    p_tests = []
    for dname, _, _ in datasets:
        rows = loaded_rows[dname]
        b21, c21, p21 = _mcnemar_pair(rows, raw_verdicts[(dname, "A1_single_site")], raw_verdicts[(dname, "A2_structural")])
        p_tests.append({"dataset": dname, "cmp": "A2_vs_A1", "b": b21, "c": c21, "p_raw": p21})
    adj = holm([t["p_raw"] for t in p_tests])
    for t, pa in zip(p_tests, adj):
        t["p_holm"] = round(pa, 6)
        t["p_raw"] = round(t["p_raw"], 6)

    retrieval = {
        "nl_retrieval_code": _eval_retrieval(HERE / "datasets" / "nl_retrieval_code.json", "python", corpus_task="code", model_dir=model_dir),
        "nl_retrieval_memory": _eval_retrieval(HERE / "datasets" / "nl_retrieval_memory.json", "python", corpus_task="memory", model_dir=model_dir),
    }

    summary = {
        "checkpoints": ckpt_meta,
        "yagni_pruned_arms": {
            "A3_late_interaction": "Pruned per Phase 2 YAGNI gate: +0.0 pp on s4_structural_{python,rust} (0.6667 vs 0.6667) and -1.54 pp regression on track_a_python S1 (0.9796 vs 0.9950)."
        },
        "cold_vs_warm_track_a": cold_vs_warm,
        "ablation_cold": ablation,
        "mcnemar_holm": p_tests,
        "retrieval_v3_zero_shot": retrieval,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
