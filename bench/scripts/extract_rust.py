"""Extract self-contained Rust functions from a pinned corpus.

The acceptance test is mechanical: the function must compile with `rustc --test`
in a file that contains only itself (plus file-local type definitions) and must
produce stable output for five primitive argument lists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from corpora import normalized_tokens

FN_RE = re.compile(
    r"^(?P<vis>pub(?:\([^)]*\))?\s+)?fn\s+(?P<name>\w+)\s*(?:<[^>]*>)?\s*\("
)
PARAM_TYPES = {
    "usize", "u8", "u16", "u32", "u64", "u128", "i32", "i64", "i128", "bool",
    "char", "&str", "&[u8]", "String", "&[&str]", "&[String]",
}
ALWAYS_ALLOWED_TYPES = {
    "String", "Vec", "Option", "Some", "None", "Result", "Ok", "Err", "Box",
}
ALLOWED_PATHS = (
    "String::", "Vec::", "u8::", "u16::", "u32::", "u64::", "usize::", "i32::",
    "i64::", "char::", "Ordering::",
)
BLOCKED_TOKENS = re.compile(
    r"\b(self|Self|impl|dyn|async|await|unsafe|crate|super|macro_rules)\b"
)


@dataclass
class RustUnit:
    qualname: str
    file: str
    line: int
    text: str
    tokens: int
    params: list[tuple[str, str]]
    ret: str
    prelude: str


def _match_brace(lines: list[str], start: int) -> int:
    depth = 0
    seen = False
    for idx in range(start, len(lines)):
        for ch in lines[idx]:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth == 0:
                    return idx
    return -1


def _test_module_ranges(lines: list[str]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for idx, line in enumerate(lines):
        if re.search(r"#\[cfg\(test\)\]", line):
            probe = idx + 1
            while probe < len(lines) and probe - idx <= 3:
                if re.search(r"\bmod\s+\w+\s*\{", lines[probe]):
                    end = _match_brace(lines, probe)
                    if end > 0:
                        ranges.append((idx, end))
                    break
                probe += 1
    return ranges


def _split_params(raw: str) -> list[tuple[str, str]] | None:
    raw = raw.strip()
    if not raw:
        return []
    parts: list[str] = []
    depth = 0
    current = ""
    for ch in raw:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    params: list[tuple[str, str]] = []
    for part in parts:
        part = part.strip().removeprefix("mut ").strip()
        name, sep, ty = part.partition(":")
        name, ty = name.strip(), ty.strip()
        if not sep or not name or " " in name or "&mut" in ty:
            return None
        params.append((name, ty))
    return params


def supported(ty: str) -> bool:
    ty = ty.strip()
    if ty in PARAM_TYPES:
        return True
    if ty.startswith("Option<") and ty.endswith(">"):
        return supported(ty[7:-1])
    if ty.startswith("Vec<") and ty.endswith(">"):
        return supported(ty[4:-1])
    return False


def bundle_for(text: str, lines: list[str]) -> str | None:
    """Inline the file-local type definitions and impls the function references."""
    referenced = {
        name
        for name in re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", text)
        if name not in ALWAYS_ALLOWED_TYPES
    }
    chunks: list[str] = []
    for name in sorted(referenced):
        found = False
        for idx, line in enumerate(lines):
            if re.match(rf"(pub(?:\([^)]*\))?\s+)?(struct|enum|type|union)\s+{name}\b", line):
                end = _match_brace(lines, idx) if "{" in line else idx
                if end < 0:
                    continue
                derive = (
                    ""
                    if idx > 0 and "#[derive" in lines[idx - 1]
                    else "#[derive(Debug, PartialEq, Clone)]\n"
                )
                chunks.append(derive + "\n".join(lines[idx : end + 1]))
                found = True
                break
        if not found:
            return None
        for idx, line in enumerate(lines):
            if re.match(rf"impl\s+{name}\b", line):
                end = _match_brace(lines, idx)
                if end > 0:
                    chunks.append("\n".join(lines[idx : end + 1]))
    return "\n\n".join(chunks)


TYPE_DEF_RE = re.compile(r"^(?P<vis>pub(?:\([^)]*\))?\s+)?(struct|enum|type|union)\s+(?P<name>\w+)\b")
IMPL_RE = re.compile(r"^impl\s+(?P<name>\w+)\b")


def build_type_index(files: list[Path]) -> dict[str, dict]:
    """Index file-level type definitions and inherent impls crate-wide."""
    index: dict[str, dict] = {}
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for idx, line in enumerate(lines):
            match = TYPE_DEF_RE.match(line)
            if match:
                end = _match_brace(lines, idx) if "{" in line else idx
                if end < 0:
                    continue
                derive = (
                    ""
                    if idx > 0 and "#[derive" in lines[idx - 1]
                    else "#[derive(Debug, PartialEq, Clone)]\n"
                )
                entry = index.setdefault(match.group("name"), {"def": "", "impls": []})
                if not entry["def"]:
                    entry["def"] = derive + "\n".join(lines[idx : end + 1])
            match = IMPL_RE.match(line)
            if match:
                end = _match_brace(lines, idx)
                if end > 0:
                    entry = index.setdefault(match.group("name"), {"def": "", "impls": []})
                    entry["impls"].append("\n".join(lines[idx : end + 1]))
    return index


def bundle_for_index(text: str, index: dict[str, dict]) -> str | None:
    referenced = {
        name
        for name in re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", text)
        if name not in ALWAYS_ALLOWED_TYPES
    }
    chunks: list[str] = []
    for name in sorted(referenced):
        entry = index.get(name)
        if entry is None or not entry["def"]:
            return None
        chunks.append(entry["def"])
        chunks.extend(entry["impls"])
    return "\n\n".join(chunks)


def extract_rust(
    files: list[Path],
    base: Path,
    min_tokens: int = 14,
    max_tokens: int = 220,
    allow_bundle: bool = True,
    type_index: dict[str, dict] | None = None,
) -> list[RustUnit]:
    units: list[RustUnit] = []
    seen: set[str] = set()
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        skip = _test_module_ranges(lines)
        idx = 0
        while idx < len(lines):
            if any(start <= idx <= end for start, end in skip):
                idx += 1
                continue
            match = FN_RE.match(lines[idx])
            if not match:
                idx += 1
                continue
            start = idx
            end = _match_brace(lines, idx)
            if end < 0:
                idx += 1
                continue
            idx = end + 1
            text = "\n".join(lines[start : end + 1]).strip()
            tokens = len(normalized_tokens(text))
            if not (min_tokens <= tokens <= max_tokens) or len(text.splitlines()) > 40:
                continue
            sig = text[: text.find("{")] if "{" in text else text
            open_idx, close_idx = sig.find("("), sig.rfind(")")
            if open_idx < 0 or close_idx < open_idx:
                continue
            params = _split_params(sig[open_idx + 1 : close_idx])
            if params is None or not all(supported(ty) for _, ty in params):
                continue
            ret_match = re.search(r"->\s*([^\{]+)\s*$", sig)
            ret = ret_match.group(1).strip() if ret_match else "()"
            if ret != "()" and not supported(ret):
                continue
            body = text[text.find("{") :]
            if BLOCKED_TOKENS.search(body) or "?" in body:
                continue
            stripped = body
            for allowed_path in ALLOWED_PATHS:
                stripped = stripped.replace(allowed_path, "")
            if "::" in stripped or re.search(r"<\s*'|&\s*'", body):
                continue
            if re.search(rf"\b{match.group('name')}\s*\(", body):
                continue
            named = re.sub(r"\b(String|Vec|Some|None|Option|Ordering)\b", "", body)
            if re.search(r"\b[A-Z][A-Za-z0-9_]*\b", named) and not allow_bundle:
                continue
            if allow_bundle:
                prelude = (
                    bundle_for_index(text, type_index)
                    if type_index is not None
                    else bundle_for(text, lines)
                )
            else:
                prelude = ""
            if prelude is None:
                continue
            key = re.sub(r"\s+", " ", text)
            if key in seen:
                continue
            seen.add(key)
            units.append(
                RustUnit(
                    qualname=match.group("name"),
                    file=path.relative_to(base).as_posix(),
                    line=start + 1,
                    text=text,
                    tokens=tokens,
                    params=params,
                    ret=ret,
                    prelude=prelude,
                )
            )
        continue
    units.sort(key=lambda u: (u.file, u.line))
    return units
