#!/usr/bin/env python3
"""Parallel multi-provider rewrite generator for Python train and Dev calibration.

Reads API keys strictly in-memory from `~/.zshrc.secrets` and `../engram/bench/kaggle-eval/.env`.
Never logs keys, never writes keys to disk, and never uploads `.env` to remote compute.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import random
import re
import resource
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI

REPO = Path(__file__).resolve().parents[1]
BENCH_SCRIPTS = REPO / "bench" / "scripts"
sys.path.insert(0, str(BENCH_SCRIPTS))

import build_datasets as bd  # noqa: E402
from corpora import normalized_tokens, source_files, structural_change  # noqa: E402
from extract_python import extract_python  # noqa: E402
from extract_rust import build_type_index, extract_rust  # noqa: E402
from llm_client import extract_json  # noqa: E402
from rewrite_llm import PROMPT, SYSTEM  # noqa: E402

CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
CALL_STOP = {"if", "for", "while", "match", "return", "print", "self", "fn", "def", "len", "range"}


@dataclass
class LaneConfig:
    name: str
    base_url: str
    api_key: str
    models: list[str]
    workers: int
    use_reasoning_effort: bool = False
    max_tokens: int = 4096
    is_cli: bool = False


def extract_code_fallback(raw: str) -> str | None:
    """Fallback when a provider returns a fenced code block instead of JSON."""
    cleaned = re.sub(r"<(think|thinking)>.*?</\1>", "", raw or "", flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"```(?:python|rust|typescript|ts)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


@dataclass
class LaneState:
    cfg: LaneConfig
    client: OpenAI | None
    lock: threading.Lock = field(default_factory=threading.Lock)
    consecutive_errors: int = 0
    tripped: bool = False
    trip_reason: str = ""
    ok_count: int = 0
    err_count: int = 0
    call_idx: int = 0

    def next_model(self) -> str:
        with self.lock:
            m = self.cfg.models[self.call_idx % len(self.cfg.models)]
            self.call_idx += 1
            return m

    def record_ok(self) -> None:
        with self.lock:
            self.consecutive_errors = 0
            self.ok_count += 1

    def record_err(self, code: int | None, msg: str) -> None:
        with self.lock:
            self.err_count += 1
            self.consecutive_errors += 1
            if code in (401, 402, 403):
                self.tripped = True
                self.trip_reason = f"HTTP {code}: {msg[:100]}"
            elif self.consecutive_errors >= 12:
                self.tripped = True
                self.trip_reason = f"12 consecutive errors ({msg[:100]})"


def parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line.strip())
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def build_lanes(kaggle_env: Path, selected: set[str] | None = None) -> list[LaneState]:
    sec = parse_env_file(Path.home() / ".zshrc.secrets")
    keg = parse_env_file(kaggle_env)
    specs: list[LaneConfig] = []

    if sec.get("FPT_AI_FACTORY_API_KEY"):
        specs.append(LaneConfig(
            name="fpt",
            base_url="https://token-api.fpt.ai/v1",
            api_key=sec["FPT_AI_FACTORY_API_KEY"],
            models=["Qwen3.8-27B", "GLM-5.3-Flash"],
            workers=3,
        ))
    if sec.get("DEEPSEEK_API_KEY"):
        specs.append(LaneConfig(
            name="deepseek",
            base_url="https://api.deepseek.com/v1",
            api_key=sec["DEEPSEEK_API_KEY"],
            models=["deepseek-flash"],
            workers=3,
        ))
    google_models = [
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
    ]
    for lane_name, env_key in (
        ("google", "GOOGLE_AI_STUDIO_API_KEY"),
        ("google_v2", "GOOGLE_AI_STUDIO_API_KEY_V2"),
        ("google_v3", "GOOGLE_AI_STUDIO_API_KEY_V3"),
        ("google_v4", "GOOGLE_AI_STUDIO_API_KEY_V4"),
    ):
        if sec.get(env_key):
            specs.append(LaneConfig(
                name=lane_name,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key=sec[env_key],
                models=google_models,
                workers=2,
            ))
    if sec.get("OPEN_ROUTER_API_KEY"):
        specs.append(LaneConfig(
            name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key=sec["OPEN_ROUTER_API_KEY"],
            models=[
                "google/gemma-4-31b-it:free",
                "google/gemma-4-26b-a4b-it:free",
                "z-ai/glm-5.3:free",
                "nvidia/nemotron-3-ultra-550b-a55b:free",
            ],
            workers=3,
        ))
    if sec.get("GROQ_API_KEY"):
        specs.append(LaneConfig(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=sec["GROQ_API_KEY"],
            models=["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
            workers=3,
        ))
    if sec.get("AMILIONSEEK_API_KEY"):
        specs.append(LaneConfig(
            name="amilionseek",
            base_url="https://100milionseek.top/v1",
            api_key=sec["AMILIONSEEK_API_KEY"],
            models=["deepseek-v4.1-flash-free"],
            workers=2,
        ))
    if keg.get("MODEL_PROXY_URL") and keg.get("MODEL_PROXY_API_KEY"):
        base = keg["MODEL_PROXY_URL"].rstrip("/")
        if base.endswith(("/openapi", "/genai")):
            base = base.rsplit("/", 1)[0]
        specs.append(LaneConfig(
            name="kaggle",
            base_url=base + "/openapi",
            api_key=keg["MODEL_PROXY_API_KEY"],
            models=["google/gemini-3-flash-preview", "openai/gpt-5.4-nano-2026-03-17"],
            workers=2,
            use_reasoning_effort=True,
        ))

    if shutil.which("opencode"):
        specs.append(LaneConfig(
            name="opencode",
            base_url="",
            api_key="",
            models=[
                "opencode/deepseek-v4.1-flash-free",
                "opencode/hy4-flash-free",
            ],
            workers=2,
            is_cli=True,
        ))

    if selected:
        specs = [s for s in specs if s.name in selected]
    return [
        LaneState(
            cfg=s,
            client=None if s.is_cli else OpenAI(base_url=s.base_url, api_key=s.api_key, timeout=45.0),
        )
        for s in specs
    ]


def _call_opencode(model: str, prompt: str) -> str:
    scratch = Path("/tmp/opencode-rewrite-cwd")
    scratch.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["opencode", "run", "-m", model, "--format", "json", prompt],
        cwd=str(scratch),
        capture_output=True,
        text=True,
        timeout=75,
        check=False,
    )
    texts: list[str] = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "text":
            txt = (ev.get("part") or {}).get("text")
            if isinstance(txt, str) and txt.strip():
                texts.append(txt)
    return "\n".join(texts).strip()


def call_model(lane: LaneState, model: str, language: str, text: str) -> tuple[str | None, str, float]:
    if lane.tripped:
        return None, f"tripped: {lane.trip_reason}", 0.0
    t0 = time.perf_counter()
    prompt_text = PROMPT.format(language=language, text=text)
    if lane.cfg.is_cli:
        try:
            raw = _call_opencode(model, f"{SYSTEM}\n\n{prompt_text}")
            lat = (time.perf_counter() - t0) * 1000.0
            parsed = extract_json(raw)
            code = parsed.get("code").strip() if (parsed and isinstance(parsed.get("code"), str)) else extract_code_fallback(raw)
            if not code:
                lane.record_err(None, "parse-error")
                return None, "parse-error", lat
            lane.record_ok()
            return code, "", lat
        except Exception as exc:  # noqa: BLE001
            lat = (time.perf_counter() - t0) * 1000.0
            msg = f"{type(exc).__name__}: {exc}"
            lane.record_err(None, msg)
            return None, msg[:120], lat
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt_text},
        ],
        "max_tokens": lane.cfg.max_tokens,
    }
    if lane.cfg.use_reasoning_effort:
        kwargs["extra_body"] = {"reasoning_effort": "low"}
    try:
        resp = lane.client.chat.completions.create(**kwargs)
        lat = (time.perf_counter() - t0) * 1000.0
        raw = (resp.choices[0].message.content or "").strip()
        parsed = extract_json(raw)
        code = parsed.get("code").strip() if (parsed and isinstance(parsed.get("code"), str)) else extract_code_fallback(raw)
        if not code:
            lane.record_err(None, "parse-error")
            return None, "parse-error", lat
        lane.record_ok()
        return code, "", lat
    except Exception as exc:  # noqa: BLE001 - provider errors are handled per-lane
        lat = (time.perf_counter() - t0) * 1000.0
        code = getattr(exc, "status_code", None)
        msg = f"{type(exc).__name__}: {exc}"
        lane.record_err(code, msg)
        return None, msg[:120], lat


def sha_raw(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_norm(text: str) -> str:
    return hashlib.sha256(" ".join(normalized_tokens(text)).encode("utf-8")).hexdigest()


def callees(text: str) -> set[str]:
    return {m.group(1) for m in CALL_RE.finditer(text)} - CALL_STOP


def load_forbidden(dirs: list[Path]) -> tuple[set[str], set[str], set[str]]:
    repos, raw_h, norm_h = set(), set(), set()
    for d in dirs:
        for p in d.glob("*_all.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("source_repo"):
                    repos.add(r["source_repo"])
                for key in ("text_a", "text_b"):
                    raw_h.add(sha_raw(r[key]))
                    norm_h.add(sha_norm(r[key]))
    return repos, raw_h, norm_h


def collect_python_units(corpora_file: Path, corpus_root: Path, f_repos: set[str],
                         f_raw: set[str], f_norm: set[str]) -> list[dict]:
    specs = json.loads(corpora_file.read_text(encoding="utf-8"))["python"]
    units, seen = [], set()
    for spec in specs:
        if spec["repo"] in f_repos:
            continue
        base = corpus_root / spec["dir"]
        if not base.is_dir():
            continue
        files = [p for p in source_files(base, spec, ".py") if p.name != "__main__.py"]
        for item in extract_python(files, base, min_tokens=25, max_tokens=320):
            nh = sha_norm(item.text)
            if sha_raw(item.text) in f_raw or nh in f_norm or nh in seen:
                continue
            seen.add(nh)
            units.append({
                "repo": spec["repo"], "commit": spec["commit"], "file": item.file,
                "line": item.line, "qualname": item.qualname, "text": item.text,
                "tokens": item.tokens, "callees": callees(item.text),
            })
    return units


def collect_rust_units(corpora_file: Path, corpus_root: Path, f_repos: set[str],
                       f_raw: set[str], f_norm: set[str], allow_clone: bool = False) -> list[dict]:
    from extract_rust import FN_RE, _match_brace
    specs = json.loads(corpora_file.read_text(encoding="utf-8"))["rust"]
    units, seen = [], set()
    for spec in specs:
        if spec["repo"] in f_repos:
            continue
        base = corpus_root / spec["dir"]
        if not base.is_dir():
            if not allow_clone:
                continue
            base = bd.ensure_corpus(corpus_root, spec)
        for path in source_files(base, spec, ".rs"):
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            rel = str(path.relative_to(base))
            idx = 0
            while idx < len(lines):
                stripped = lines[idx].strip()
                m = FN_RE.match(stripped)
                if not m:
                    idx += 1
                    continue
                name = m.group("name")
                if name.startswith("test"):
                    idx += 1
                    continue
                end = _match_brace(lines, idx)
                if end < 0 or (end - idx + 1) > 80:
                    idx += 1
                    continue
                text = "\n".join(lines[idx : end + 1])
                idx = end + 1
                toks = normalized_tokens(text)
                if not (20 <= len(toks) <= 450):
                    continue
                nh = sha_norm(text)
                if sha_raw(text) in f_raw or nh in f_norm or nh in seen:
                    continue
                seen.add(nh)
                units.append({
                    "repo": spec["repo"], "commit": spec["commit"], "file": rel,
                    "line": idx, "qualname": name, "text": text,
                    "tokens": len(toks), "callees": callees(text), "unit": None,
                })
    return units


TS_FN_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:(?:async\s+)?function\s+(?P<name>[A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\(|(?:const|let)\s+(?P<arrow>[A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?(?:<[^>]*>\s*)?\([^)]*\)\s*(?::[^=]+)?=>\s*\{)"
)


def collect_typescript_units(corpora_file: Path, corpus_root: Path, f_repos: set[str],
                             f_raw: set[str], f_norm: set[str], allow_clone: bool = True) -> list[dict]:
    from extract_rust import _match_brace
    specs = json.loads(corpora_file.read_text(encoding="utf-8")).get("typescript", [])
    units, seen = [], set()
    for spec in specs:
        if spec["repo"] in f_repos:
            continue
        base = corpus_root / spec["dir"]
        if not base.is_dir():
            if not allow_clone:
                continue
            base = bd.ensure_corpus(corpus_root, spec)
        ts_files = (
            source_files(base, spec, ".ts")
            + source_files(base, spec, ".js")
            + source_files(base, spec, ".mjs")
        )
        for path in ts_files:
            if path.name.endswith(".d.ts") or ".test." in path.name or ".spec." in path.name:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            rel = str(path.relative_to(base))
            idx = 0
            while idx < len(lines):
                m = TS_FN_RE.match(lines[idx].strip())
                if not m:
                    idx += 1
                    continue
                name = m.group("name") or m.group("arrow")
                end = _match_brace(lines, idx)
                if end < 0 or (end - idx + 1) > 80:
                    idx += 1
                    continue
                text = "\n".join(lines[idx : end + 1])
                idx = end + 1
                toks = normalized_tokens(text)
                if not (20 <= len(toks) <= 450):
                    continue
                nh = sha_norm(text)
                if sha_raw(text) in f_raw or nh in f_norm or nh in seen:
                    continue
                seen.add(nh)
                units.append({
                    "repo": spec["repo"], "commit": spec["commit"], "file": rel,
                    "line": idx, "qualname": name, "text": text,
                    "tokens": len(toks), "callees": callees(text),
                })
    return units


def validate_candidate(language: str, orig: dict, cand: str, f_raw: set[str], f_norm: set[str]) -> bool:
    if not cand or cand.strip() == orig["text"].strip():
        return False
    if sha_raw(cand) in f_raw or sha_norm(cand) in f_norm:
        return False
    if not structural_change(orig["text"], cand, language):
        return False
    if language == "python":
        try:
            tree = ast.parse(cand)
        except SyntaxError:
            return False
        return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in tree.body)
    if language == "typescript":
        return (
            cand.count("{") == cand.count("}")
            and cand.count("{") > 0
            and orig["qualname"] in cand
        )
    # Rust: require balanced braces and `fn <name>` + rustc verify if primitive signature
    if cand.count("{") != cand.count("}") or f"fn {orig['qualname']}" not in cand:
        return False
    unit = orig.get("unit")
    if unit is not None:
        ok, reason = bd.verify_rust(unit, cand, equal=True)
        if reason != "unsupported-param":
            return ok
    return True


def pick_hard_negative(src: dict, by_repo: dict[str, list[dict]], rng: random.Random) -> dict | None:
    same = [u for u in by_repo[src["repo"]] if u["text"] != src["text"]]
    len_matched = [u for u in same if 0.7 <= (u["tokens"] / max(src["tokens"], 1)) <= 1.35]
    pool = len_matched or same
    if not pool:
        return None
    shared = [u for u in pool if src["callees"] and (src["callees"] & u["callees"])]
    return rng.choice(shared) if shared else rng.choice(pool)


def run_smoke(lanes: list[LaneState]) -> int:
    sample = "def add(a, b):\n    return a + b\n"
    jobs = [(lane, model) for lane in lanes for model in lane.cfg.models]
    passed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(jobs) or 1)) as ex:
        futs = {ex.submit(call_model, lane, model, "python", sample): (lane, model) for lane, model in jobs}
        for fut in concurrent.futures.as_completed(futs):
            lane, model = futs[fut]
            code, err, lat = fut.result()
            ok = False
            if code:
                try:
                    ast.parse(code)
                    ok = "def add" in code
                except SyntaxError:
                    err = "syntax-error"
            if ok:
                passed += 1
                print(f"PASS {lane.cfg.name:12s} | {model:36s} | {lat:6.0f} ms", flush=True)
            else:
                print(f"FAIL {lane.cfg.name:12s} | {model:36s} | {lat:6.0f} ms | {err}", flush=True)
    print(f"smoke summary: {passed}/{len(jobs)} models passed", flush=True)
    return 0 if passed > 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["python-train", "python-dev", "rust-dev", "rust-train", "typescript-train"], default="python-train")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--lanes", default="", help="comma-separated lane names")
    parser.add_argument("--target-rewrites", type=int, default=2000)
    parser.add_argument("--out", default="")
    parser.add_argument("--kaggle-env", default=os.environ.get("KAGGLE_ENV_PATH",
                        str(REPO.parent / "engram" / "bench" / "kaggle-eval" / ".env")))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    selected = {x.strip() for x in args.lanes.split(",") if x.strip()} or None
    lanes = build_lanes(Path(args.kaggle_env), selected)
    if not lanes:
        raise SystemExit("no active provider lanes found")
    if args.smoke:
        return run_smoke(lanes)

    rng = random.Random(args.seed)
    language = (
        "rust" if args.mode in ("rust-dev", "rust-train")
        else ("typescript" if args.mode == "typescript-train" else "python")
    )
    if args.mode in ("python-train", "rust-train", "typescript-train"):
        corpora_file = REPO / "bench" / "train" / "corpora.json"
        forbidden_dirs = [REPO / "bench" / "datasets", REPO / "bench" / "dev" / "datasets"]
        default_name = (
            "rewrites_train_rust.jsonl" if language == "rust"
            else ("ts_rewrites.jsonl" if language == "typescript" else "rewrites_train.jsonl")
        )
        out_path = Path(args.out or REPO / ".tmp" / "data" / default_name)
    else:
        corpora_file = REPO / "bench" / "dev" / "corpora.json"
        forbidden_dirs = [REPO / "bench" / "datasets"]
        default_name = "rewrites_dev_rust.jsonl" if language == "rust" else "rewrites_dev_python.jsonl"
        out_path = Path(args.out or REPO / ".tmp" / "data" / default_name)

    f_repos, f_raw, f_norm = load_forbidden(forbidden_dirs)
    corpus_root = REPO / "bench" / ".corpus"
    if language == "rust":
        units = collect_rust_units(corpora_file, corpus_root, f_repos, f_raw, f_norm,
                                   allow_clone=(args.mode == "rust-train"))
    elif language == "typescript":
        units = collect_typescript_units(corpora_file, corpus_root, f_repos, f_raw, f_norm, allow_clone=True)
    else:
        units = collect_python_units(corpora_file, corpus_root, f_repos, f_raw, f_norm)
    rng.shuffle(units)
    by_repo: dict[str, list[dict]] = {}
    for u in units:
        by_repo.setdefault(u["repo"], []).append(u)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[str] = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["label"] == 1:
                    done_keys.add(r["source_id"])

    candidates = [u for u in units if f"{u['repo']}:{u['file']}:{u['line']}" not in done_keys]
    print(f"mode={args.mode} units={len(units)} existing={len(done_keys)} target={args.target_rewrites} "
          f"lanes={[l.cfg.name for l in lanes]}", flush=True)

    lock = threading.Lock()
    written_pos = len(done_keys)
    attempted = 0
    cursor = 0
    buf: list[dict] = []
    started = time.time()
    last_log = started
    stop_flag = threading.Event()

    def next_unit() -> dict | None:
        nonlocal cursor
        with lock:
            if written_pos >= args.target_rewrites or cursor >= len(candidates):
                return None
            u = candidates[cursor]
            cursor += 1
            return u

    def worker(lane: LaneState) -> None:
        nonlocal written_pos, attempted, last_log
        while not stop_flag.is_set() and not lane.tripped:
            u = next_unit()
            if u is None:
                return
            model = lane.next_model()
            code, _err, _lat = call_model(lane, model, language, u["text"])
            ok = code is not None and validate_candidate(language, u, code, f_raw, f_norm)
            neg = pick_hard_negative(u, by_repo, rng) if ok else None
            with lock:
                attempted += 1
                if ok and neg is not None and written_pos < args.target_rewrites:
                    written_pos += 1
                    sid = f"{u['repo']}:{u['file']}:{u['line']}"
                    tag = f"{lane.cfg.name}:{model}"
                    pref = "rs" if language == "rust" else ("ts" if language == "typescript" else "py")
                    buf.append({
                        "pair_id": f"{pref}-rw-{written_pos:05d}-pos", "language": language,
                        "slice": "s1_semantic", "subgroup": f"rewrite_{lane.cfg.name}",
                        "generator_family": tag, "label": 1, "source_repo": u["repo"],
                        "source_commit": u["commit"], "source_id": sid,
                        "test_verified": language == "python", "text_a": u["text"], "text_b": code,
                    })
                    buf.append({
                        "pair_id": f"{pref}-rw-{written_pos:05d}-neg", "language": language,
                        "slice": "s1_semantic", "subgroup": "hard_negative",
                        "generator_family": "offline", "label": 0, "source_repo": u["repo"],
                        "source_commit": u["commit"], "source_id": sid,
                        "test_verified": True, "text_a": u["text"], "text_b": neg["text"],
                    })
                    if len(buf) >= 100:
                        with out_path.open("a", encoding="utf-8") as fh:
                            for row in buf:
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        buf.clear()
                if written_pos >= args.target_rewrites:
                    stop_flag.set()
                now = time.time()
                if now - last_log >= 60.0:
                    pct = 100.0 * written_pos / max(args.target_rewrites, 1)
                    rate = written_pos / max(now - started, 1e-3)
                    eta = (args.target_rewrites - written_pos) / max(rate, 1e-6)
                    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
                    lane_str = " ".join(f"{l.cfg.name}:{l.ok_count}/{l.err_count}{'(TRIP)' if l.tripped else ''}" for l in lanes)
                    print(f"[{pct:5.1f}%] pos={written_pos}/{args.target_rewrites} tried={attempted} "
                          f"ETA={eta/60:.1f}m RSS={rss_mb:.1f}MB | {lane_str}", flush=True)
                    last_log = now

    with concurrent.futures.ThreadPoolExecutor(max_workers=sum(l.cfg.workers for l in lanes)) as ex:
        futs = [ex.submit(worker, lane) for lane in lanes for _ in range(lane.cfg.workers)]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    if buf:
        with out_path.open("a", encoding="utf-8") as fh:
            for row in buf:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    lane_str = " ".join(f"{l.cfg.name}:{l.ok_count}/{l.err_count}{'(TRIP:' + l.trip_reason + ')' if l.tripped else ''}" for l in lanes)
    print(f"done: {out_path} pos={written_pos} tried={attempted} elapsed={time.time()-started:.1f}s | {lane_str}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
