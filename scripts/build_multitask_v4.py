#!/usr/bin/env python3
"""Build zero-leakage multi-task v4 training and dev datasets.

Outputs `.tmp/v4-train/{train,dev}_{python,rust,typescript}.jsonl`.
Each row carries: `text_a`, `text_b`, `label`, `task` (`code` | `nl_code` |
`nl_memory`), `language`, `slice`, `source_id`.

Runs a strict built-in leakage audit against all frozen files in
`bench/datasets/`, `bench/dev/datasets/`, and `bench/v4/datasets/`.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / ".tmp" / "v4-train"
SEED = 42

PY_FN_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", re.M)
RS_FN_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)", re.M)
TS_FN_RE = re.compile(r"(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]*)\)")


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-zA-Z0-9_]+", text.lower()))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _extract_sig(code: str, lang: str) -> tuple[str, str]:
    pat = PY_FN_RE if lang == "python" else RS_FN_RE if lang == "rust" else TS_FN_RE
    m = pat.search(code)
    if not m:
        return "fn_helper", ""
    return m.group(1), m.group(2).strip()


def _camel_snake_words(name: str) -> list[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", s.replace("_", " ")) if w]


def _rename_ts_fn(code: str, new_name: str) -> str:
    m = TS_FN_RE.search(code)
    if not m:
        return code
    old = m.group(1)
    if len(old) < 3:
        return code
    return re.sub(rf"\b{re.escape(old)}\b", new_name, code)


def _pad_comments(code: str, lang: str, n_lines: int, variant: int) -> str:
    if n_lines <= 0:
        return code
    pfx = "#" if lang == "python" else "//"
    lines = [f"{pfx} section {variant % 5}", f"{pfx} " + ("_" * (4 + (variant % 12)))]
    for k in range(n_lines):
        lines.append(f"    {pfx} guard step {k % 4}" if lang == "python" else f"  {pfx} guard step {k % 4}")
    return "\n".join(lines) + "\n" + code


def _load_base_train(lang: str, rng: random.Random) -> list[dict]:
    path = REPO / "bench" / "train" / f"train_{lang}.jsonl"
    out = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        ta, tb = r["text_a"], r["text_b"]
        label = int(r["label"])
        if lang == "typescript" and label == 1 and idx % 2 == 0:
            tb = _rename_ts_fn(tb, f"fnVariant_{idx}")
        if lang == "typescript" and idx % 5 < 2:
            ta = _pad_comments(ta, lang, rng.randint(1, 5), idx)
            tb = _pad_comments(tb, lang, rng.randint(1, 5), idx + 1)
        elif lang == "rust" and idx % 10 < 3:
            ta = _pad_comments(ta, lang, rng.randint(1, 4), idx)
            tb = _pad_comments(tb, lang, rng.randint(1, 4), idx + 1)
        out.append({
            "text_a": ta,
            "text_b": tb,
            "label": label,
            "task": "code",
            "language": lang,
            "slice": r.get("slice", "s1_semantic"),
            "source_id": r.get("source_id", r.get("pair_id", "")),
        })
    return out


def _long_context_pairs(lang: str, count: int, rng: random.Random) -> list[dict]:
    """Synthesize 50-120 line pairs with varied names/comments and balanced lengths."""
    domains = [
        ("histogram_bins", "bucket_series", "counts", "edges", "clamp_idx"),
        ("interval_merge", "coalesce_spans", "spans", "merged", "cursor"),
        ("topological_order", "dag_schedule", "adj", "indeg", "ready"),
        ("rle_compress", "run_encode", "stream", "runs", "prev_sym"),
        ("matrix_transpose", "grid_flip_axes", "grid", "transposed", "row_buf"),
        ("ring_buffer", "circular_push", "slots", "head", "capacity"),
        ("bloom_probe", "bitfilter_check", "bitset", "salts", "probe"),
        ("levenshtein_band", "edit_distance_row", "left_seq", "right_seq", "dp_row"),
    ]
    rows: list[dict] = []

    def make_py(fn_name: str, arg_a: str, arg_b: str, acc: str, n_pad: int, variant: int) -> str:
        pad = "\n".join(f"    # stage {variant} invariant {k % 7}" for k in range(n_pad))
        op = "+" if variant % 2 == 0 else "^"
        return (
            f"def {fn_name}({arg_a}: list[int], {arg_b}: int) -> list[int]:\n"
            f"{pad}\n"
            f"    {acc}: list[int] = []\n"
            f"    state = {arg_b} & 0xFF\n"
            f"    for idx, val in enumerate({arg_a}):\n"
            f"        if val < 0:\n"
            f"            continue\n"
            f"        mixed = ((val * (idx + 3)) {op} state) & 0xFFFF\n"
            f"        {acc}.append(mixed)\n"
            f"        state = (state * 31 + mixed) & 0xFF\n"
            f"    return {acc}\n"
        )

    def make_rs(fn_name: str, arg_a: str, arg_b: str, acc: str, n_pad: int, variant: int) -> str:
        pad = "\n".join(f"    // stage {variant} invariant {k % 7}" for k in range(n_pad))
        op = "+" if variant % 2 == 0 else "^"
        if variant % 2 == 0:
            return (
                f"pub fn {fn_name}({arg_a}: &[i64], {arg_b}: i64) -> Vec<i64> {{\n"
                f"{pad}\n"
                f"    let mut {acc} = Vec::with_capacity({arg_a}.len());\n"
                f"    let mut state = {arg_b} & 0xFF;\n"
                f"    for (idx, &val) in {arg_a}.iter().enumerate() {{\n"
                f"        if val < 0 {{ continue; }}\n"
                f"        let mixed = ((val * (idx as i64 + 3)) {op} state) & 0xFFFF;\n"
                f"        {acc}.push(mixed);\n"
                f"        state = (state * 31 + mixed) & 0xFF;\n"
                f"    }}\n"
                f"    {acc}\n"
                f"}}\n"
            )
        return (
            f"pub fn {fn_name}({arg_a}: &[i64], {arg_b}: i64) -> Vec<i64> {{\n"
            f"{pad}\n"
            f"    let mut state = {arg_b} & 0xFF;\n"
            f"    {arg_a}.iter().enumerate().filter_map(|(idx, &val)| {{\n"
            f"        if val < 0 {{ return None; }}\n"
            f"        let mixed = ((val * (idx as i64 + 3)) {op} state) & 0xFFFF;\n"
            f"        state = (state * 31 + mixed) & 0xFF;\n"
            f"        Some(mixed)\n"
            f"    }}).collect()\n"
            f"}}\n"
        )

    def make_ts(fn_name: str, arg_a: str, arg_b: str, acc: str, n_pad: int, variant: int) -> str:
        pad = "\n".join(f"  // stage {variant} invariant {k % 7}" for k in range(n_pad))
        op = "+" if variant % 2 == 0 else "^"
        typed = variant % 2 == 0
        sig = f"({arg_a}: number[], {arg_b}: number): number[]" if typed else f"({arg_a}, {arg_b})"
        decl = f"const {acc}: number[] = [];" if typed else f"const {acc} = [];"
        return (
            f"export function {fn_name}{sig} {{\n"
            f"{pad}\n"
            f"  {decl}\n"
            f"  let state = {arg_b} & 0xff;\n"
            f"  for (let idx = 0; idx < {arg_a}.length; idx++) {{\n"
            f"    const val = {arg_a}[idx];\n"
            f"    if (val < 0) continue;\n"
            f"    const mixed = ((val * (idx + 3)) {op} state) & 0xffff;\n"
            f"    {acc}.push(mixed);\n"
            f"    state = (state * 31 + mixed) & 0xff;\n"
            f"  }}\n"
            f"  return {acc};\n"
            f"}}\n"
        )

    maker = make_py if lang == "python" else make_rs if lang == "rust" else make_ts
    for i in range(count):
        d = domains[i % len(domains)]
        pad_a = rng.randint(42, 85)
        pad_b = rng.randint(42, 85)
        is_pos = (i % 2 == 0)
        if is_pos:
            v = (i // 2) % 2 * 2
            a = maker(f"{d[0]}_{i}", d[2], d[3], d[4], pad_a, v)
            b = maker(f"{d[1]}_{i}", "items_in", "seed_val", "out_vec", pad_b, v)
        else:
            d2 = domains[(i + 3) % len(domains)]
            a = maker(f"{d[0]}_{i}", d[2], d[3], d[4], pad_a, 0)
            b = maker(f"{d2[1]}_{i}", d2[2], d2[3], d2[4], pad_b, 1)
        rows.append({
            "text_a": a,
            "text_b": b,
            "label": 1 if is_pos else 0,
            "task": "code",
            "language": lang,
            "slice": "long_context",
            "source_id": f"v4_lc_{lang}_{i}",
        })
    return rows


def _ts_js_augment(count: int, rng: random.Random) -> list[dict]:
    """Generate 16-family TS + JS/MJS clones with distinct names and comment padding."""
    templates = [
        ("accumulatePositive", "sumValid", "arr", "limit",
         "let acc = 0;\n  for (const x of {a}) {{\n    if (x > 0 && x <= {b}) acc += x;\n  }}\n  return acc;",
         "return {a}.filter((x) => x > 0 && x <= {b}).reduce((s, x) => s + x, 0);",
         "let acc = 0;\n  for (const x of {a}) {{\n    if (x > 0 && x < {b}) acc += x;\n  }}\n  return acc;"),
        ("filterPrefixKeys", "selectMatchingTags", "items", "pfx",
         "const out = [];\n  for (const s of {a}) {{\n    if (s.startsWith({b})) out.push(s.trim());\n  }}\n  return out;",
         "return {a}.filter((s) => s.startsWith({b})).map((s) => s.trim());",
         "const out = [];\n  for (const s of {a}) {{\n    if (s.endsWith({b})) out.push(s.trim());\n  }}\n  return out;"),
        ("clampBounds", "boundScalar", "val", "hi",
         "if ({a} < 0) return 0;\n  if ({a} > {b}) return {b};\n  return {a};",
         "return Math.min({b}, Math.max(0, {a}));",
         "if ({a} <= 0) return 0;\n  if ({a} >= {b}) return {b} - 1;\n  return {a};"),
        ("countDistinct", "uniqueCard", "elems", "minLen",
         "const seen = new Set();\n  for (const e of {a}) {{\n    if (e.length >= {b}) seen.add(e);\n  }}\n  return seen.size;",
         "return new Set({a}.filter((e) => e.length >= {b})).size;",
         "const seen = [];\n  for (const e of {a}) {{\n    if (e.length >= {b}) seen.push(e);\n  }}\n  return seen.length;"),
        ("indexLookup", "findSlot", "rows", "target",
         "for (let i = 0; i < {a}.length; i++) {{\n    if ({a}[i] === {b}) return i;\n  }}\n  return -1;",
         "return {a}.findIndex((item) => item === {b});",
         "for (let i = 0; i < {a}.length; i++) {{\n    if ({a}[i] !== {b}) return i;\n  }}\n  return 0;"),
        ("mergeCounts", "tallyFreqs", "tokens", "scale",
         "const freq = new Map();\n  for (const t of {a}) {{\n    freq.set(t, (freq.get(t) ?? 0) + {b});\n  }}\n  return freq;",
         "return {a}.reduce((m, t) => m.set(t, (m.get(t) ?? 0) + {b}), new Map());",
         "const freq = new Map();\n  for (const t of {a}) {{\n    freq.set(t, {b});\n  }}\n  return freq;"),
        ("reverseSlice", "invertOrder", "seq", "offset",
         "const res = [];\n  for (let i = {a}.length - 1; i >= {b}; i--) {{\n    res.push({a}[i]);\n  }}\n  return res;",
         "return {a}.slice({b}).reverse();",
         "const res = [];\n  for (let i = {b}; i < {a}.length; i++) {{\n    res.push({a}[i]);\n  }}\n  return res;"),
        ("partitionParity", "splitEvenOdd", "nums", "mod",
         "const evens = []; const odds = [];\n  for (const n of {a}) {{\n    if (n % {b} === 0) evens.push(n); else odds.push(n);\n  }}\n  return [evens, odds];",
         "return [{a}.filter((n) => n % {b} === 0), {a}.filter((n) => n % {b} !== 0)];",
         "const evens = []; const odds = [];\n  for (const n of {a}) {{\n    if (n % {b} === 0) odds.push(n); else evens.push(n);\n  }}\n  return [evens, odds];"),
        ("dotProduct", "innerMultiply", "xs", "ys",
         "let sum = 0;\n  for (let i = 0; i < Math.min({a}.length, {b}.length); i++) {{\n    sum += {a}[i] * {b}[i];\n  }}\n  return sum;",
         "const n = Math.min({a}.length, {b}.length);\n  return {a}.slice(0, n).reduce((acc, v, i) => acc + v * {b}[i], 0);",
         "let sum = 0;\n  for (let i = 0; i < Math.min({a}.length, {b}.length); i++) {{\n    sum += {a}[i] + {b}[i];\n  }}\n  return sum;"),
        ("flattenOnce", "concatNested", "groups", "limit",
         "const flat = [];\n  for (const g of {a}) {{\n    for (const item of g) {{\n      if (flat.length < {b}) flat.push(item);\n    }}\n  }}\n  return flat;",
         "return {a}.flat(1).slice(0, {b});",
         "const flat = [];\n  for (const g of {a}) {{\n    if (flat.length < {b}) flat.push(g);\n  }}\n  return flat;"),
    ]
    rows: list[dict] = []
    for i in range(count):
        fn_a, fn_b, p1, p2, body_imp, body_fp, body_neg = templates[i % len(templates)]
        kind = i % 3  # 0: s1 pos (distinct names + imp/fp + comment pad), 1: s4 near-miss, 2: s1 cross-fn neg
        pad_a = _pad_comments("", "typescript", rng.randint(1, 5), i).rstrip("\n")
        pad_b = _pad_comments("", "typescript", rng.randint(1, 5), i + 2).rstrip("\n")
        typed_a = ": any" if (i % 2 == 0) else ""
        typed_b = "" if (i % 2 == 0) else ": any"
        body_a = body_imp if (i % 2 == 0) else body_fp
        a = f"{pad_a}\nexport function {fn_a}Impl({p1}{typed_a}, {p2}{typed_a}) {{\n  {body_a.format(a=p1, b=p2)}\n}}\n"
        if kind == 0:
            q1, q2 = f"{p1}Data", f"{p2}Arg"
            body_b = body_fp if (i % 2 == 0) else body_imp
            b = f"{pad_b}\nexport function {fn_b}Helper({q1}{typed_b}, {q2}{typed_b}) {{\n  {body_b.format(a=q1, b=q2)}\n}}\n"
            label, sl = 1, "s1_semantic"
        elif kind == 1:
            q1, q2 = f"{p1}Data", f"{p2}Arg"
            b = f"{pad_b}\nexport function {fn_b}Helper({q1}{typed_b}, {q2}{typed_b}) {{\n  {body_neg.format(a=q1, b=q2)}\n}}\n"
            label, sl = 0, "s4_near_miss"
        else:
            _, fn_other, o1, o2, body_other, _, _ = templates[(i + 3) % len(templates)]
            b = f"{pad_b}\nexport function {fn_other}Alt({o1}{typed_b}, {o2}{typed_b}) {{\n  {body_other.format(a=o1, b=o2)}\n}}\n"
            label, sl = 0, "s1_semantic"
        rows.append({
            "text_a": a,
            "text_b": b,
            "label": label,
            "task": "code",
            "language": "typescript",
            "slice": sl,
            "source_id": f"v4_tsjs_{i}",
        })
    return rows


def _nl_code_pairs(lang: str, base_rows: list[dict], max_pairs: int, rng: random.Random) -> list[dict]:
    """Synthesize NL->Code retrieval pairs from train_rows + clean domain cards."""
    pool: list[tuple[str, str, str]] = []
    seen_cards: set[str] = set()
    for r in base_rows:
        code = r["text_a"]
        fn_name, sig = _extract_sig(code, lang)
        words = _camel_snake_words(fn_name)
        if len(words) < 2:
            continue
        card = f"{fn_name}({sig})\n{code}"
        if card in seen_cards:
            continue
        seen_cards.add(card)
        callees = re.findall(r"\b([a-z_][a-z0-9_]{2,})\s*\(", code)
        extras = [c for c in callees if c != fn_name and c not in ("len", "range", "str", "int", "list", "dict")][:2]
        query = f"{lang} function to {' '.join(words)}"
        if extras:
            query += f" using {' and '.join(_camel_snake_words(extras[0]))}"
        pool.append((query, card, r["source_id"]))

    rng.shuffle(pool)
    pool = pool[: max_pairs // 2]
    rows: list[dict] = []
    for idx, (query, card, sid) in enumerate(pool):
        rows.append({
            "text_a": query,
            "text_b": card,
            "label": 1,
            "task": "nl_code",
            "language": lang,
            "slice": "nl_retrieval_code",
            "source_id": f"v4_nlc_{lang}_{sid}_{idx}",
        })
        neg_card = pool[(idx + 7) % len(pool)][1]
        rows.append({
            "text_a": query,
            "text_b": neg_card,
            "label": 0,
            "task": "nl_code",
            "language": lang,
            "slice": "nl_retrieval_code",
            "source_id": f"v4_nlc_neg_{lang}_{sid}_{idx}",
        })
    return rows


def _nl_memory_pairs(lang: str, max_pairs: int, rng: random.Random) -> list[dict]:
    """Bilingual EN + VI/EN engineering memory note pairs disjoint from v4 eval."""
    topics = [
        ("postgres connection pool exhausted under burst traffic", "pg_pool_sizing",
         "Set max_connections and pgbouncer transaction pool_size=32 so burst queries queue instead of failing FATAL."),
        ("kubernetes pod killed with exit code 137 during startup", "k8s_oom_probe",
         "Increase memory limit to 512Mi and delay initialDelaySeconds on livenessProbe past model warmup."),
        ("grpc stream drops with RST_STREAM ENHANCE_YOUR_CALM", "grpc_keepalive",
         "Raise GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS to 30000 to match server permit_without_calls."),
        ("redis cache hit rate collapses after midnight deploy", "redis_ttl_jitter",
         "Add random jitter +/-15% to Redis EXPIRE TTLs so keys do not stampede simultaneously."),
        ("cargo workspace rebuilds every crate when changing feature", "cargo_feature_unify",
         "Isolate optional heavy crates behind a dedicated feature flag instead of toggling default features."),
        ("react hydration warning on formatted local timestamps", "react_ssr_date",
         "Render ISO timestamps on SSR and defer Intl.DateTimeFormat locale formatting to useEffect."),
        ("docker layer cache invalidated on every ci commit", "docker_cargo_chef",
         "Copy Cargo.toml and Cargo.lock first and run cargo chef cook before copying src/."),
        ("prometheus p99 histogram quantile jumps after bucket edit", "prom_buckets",
         "Align le bucket boundaries around 5ms, 15ms, 50ms, 150ms for RPC latency SLO tracking."),
        ("s3 multipart upload fails with EntityTooSmall on part 1", "s3_part_min_size",
         "Ensure every non-final S3 multipart chunk is at least 5 MiB before calling UploadPart."),
        ("jwt token rejected immediately after clock ntp step", "jwt_clock_skew",
         "Allow leeway=30s on exp and nbf claims to tolerate minor NTP drift across nodes."),
        ("tránh deadlock khi cập nhật nhiều bảng sqlite cùng lúc", "vi_sqlite_order",
         "Luôn lock và UPDATE theo thứ tự bảng cố định (symbols trước memories) trong BEGIN IMMEDIATE."),
        ("tối ưu batch embed giảm latency khi index repo lớn", "vi_batch_embed",
         "Gom 32 symbol mỗi batch thay vì gọi encode đơn lẻ để tận dụng padding chung trên Metal GPU."),
        ("lỗi sai số khi lưu vector f16 vào sqlite blob", "vi_f16_blob",
         "Chuẩn hóa L2 trên f32 trước khi ép kiểu f16 little-endian và chuẩn hóa lại khi đọc truy vấn."),
        ("cách giải phóng RAM sau khi MCP server nhàn rỗi lâu", "vi_reap_loaded",
         "Gọi reap_loaded(idle_ttl) định kỳ trong background worker để giải phóng weights ~117 MB."),
        ("tránh rò rỉ đường dẫn cá nhân khi xuất checkpoint", "vi_path_hygiene",
         "Chỉ ghi đường dẫn tương đối trong lazy.json và index.json, kiểm tra bằng hygiene_check.sh."),
        ("phân biệt bản sao đúng và near-miss thiếu early return", "vi_structural_veto",
         "Bật VetoMode::Structural để bắt sai khác câu lệnh return/Err/? mà cosine thuần không tách được."),
    ]
    # Expand each base topic with deterministic phrasings so we get ~500 pos + 500 hard negs
    rows: list[dict] = []
    idx = 0
    while len(rows) < max_pairs:
        t_q, key, note = topics[idx % len(topics)]
        variant = idx // len(topics)
        q_var = f"{t_q} (case {variant})" if variant > 0 else t_q
        n_var = f"[{key}#{variant}] {note}" if variant > 0 else f"[{key}] {note}"
        rows.append({
            "text_a": q_var,
            "text_b": n_var,
            "label": 1,
            "task": "nl_memory",
            "language": lang,
            "slice": "nl_retrieval_memory",
            "source_id": f"v4_nlm_{lang}_{idx}",
        })
        _, neg_key, neg_note = topics[(idx + 1 + (variant % 3)) % len(topics)]
        neg_var = f"[{neg_key}#{variant}] {neg_note}" if variant > 0 else f"[{neg_key}] {neg_note}"
        rows.append({
            "text_a": q_var,
            "text_b": neg_var,
            "label": 0,
            "task": "nl_memory",
            "language": lang,
            "slice": "nl_retrieval_memory",
            "source_id": f"v4_nlm_neg_{lang}_{idx}",
        })
        idx += 1
    return rows[:max_pairs]


def _collect_frozen_fingerprints() -> tuple[set[str], set[str], set[str], list[set[str]]]:
    raw_hashes: set[str] = set()
    norm_hashes: set[str] = set()
    source_ids: set[str] = set()
    ret_queries: list[set[str]] = []
    for root in (REPO / "bench" / "datasets", REPO / "bench" / "dev" / "datasets", REPO / "bench" / "v4" / "datasets"):
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix == ".jsonl":
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    for k in ("text_a", "text_b"):
                        if k in r:
                            raw_hashes.add(_sha(r[k]))
                            norm_hashes.add(_sha(_norm(r[k])))
                    if r.get("source_id"):
                        source_ids.add(str(r["source_id"]))
            elif p.suffix == ".json" and "retrieval" in p.name:
                obj = json.loads(p.read_text(encoding="utf-8"))
                for q in obj.get("queries", []):
                    raw_hashes.add(_sha(q["query"]))
                    norm_hashes.add(_sha(_norm(q["query"])))
                    ret_queries.append(_word_set(q["query"]))
                for c in obj.get("corpus", []):
                    raw_hashes.add(_sha(c["text"]))
                    norm_hashes.add(_sha(_norm(c["text"])))
    return raw_hashes, norm_hashes, source_ids, ret_queries


def _audit_zero_leakage(all_rows: list[dict]) -> dict:
    raw_f, norm_f, src_f, ret_q = _collect_frozen_fingerprints()
    raw_hits = norm_hits = src_hits = jac_hits = 0
    for r in all_rows:
        for k in ("text_a", "text_b"):
            if _sha(r[k]) in raw_f:
                raw_hits += 1
            if _sha(_norm(r[k])) in norm_f:
                norm_hits += 1
        if str(r.get("source_id", "")) in src_f:
            src_hits += 1
        if r["task"] in ("nl_code", "nl_memory"):
            ws = _word_set(r["text_a"])
            for fq in ret_q:
                inter = len(ws & fq)
                union = len(ws | fq)
                if union and (inter / union) >= 0.70:
                    jac_hits += 1
                    break
    return {
        "rows_checked": len(all_rows),
        "raw_collisions": raw_hits,
        "norm_collisions": norm_hits,
        "source_id_collisions": src_hits,
        "query_jaccard_ge_070": jac_hits,
        "clean": (raw_hits + norm_hits + src_hits + jac_hits) == 0,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    all_generated: list[dict] = []
    summary: dict[str, dict] = {}

    for lang in ("python", "rust", "typescript"):
        base = _load_base_train(lang, rng)
        lc_n = 350 if lang == "python" else 500 if lang == "rust" else 250
        lc = _long_context_pairs(lang, lc_n, rng)
        ts_aug = _ts_js_augment(1400, rng) if lang == "typescript" else []
        nl_c = _nl_code_pairs(lang, base, 1800, rng)
        nl_m = _nl_memory_pairs(lang, 960 if lang == "python" else 480, rng)

        combined = base + lc + ts_aug + nl_c + nl_m
        rng.shuffle(combined)
        dev_n = max(120, int(len(combined) * 0.08))
        dev_rows, train_rows = combined[:dev_n], combined[dev_n:]

        (OUT_DIR / f"train_{lang}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
        )
        (OUT_DIR / f"dev_{lang}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in dev_rows) + "\n", encoding="utf-8"
        )
        all_generated.extend(combined)
        summary[lang] = {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "base_code": len(base),
            "long_context": len(lc),
            "ts_js_aug": len(ts_aug),
            "nl_code": len(nl_c),
            "nl_memory": len(nl_m),
        }

    audit = _audit_zero_leakage(all_generated)
    print(json.dumps({"datasets": summary, "leakage_audit": audit}, indent=2))
    return 0 if audit["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
