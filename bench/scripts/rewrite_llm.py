"""Cross-family semantic rewrite generation for the S1 slice."""

from __future__ import annotations

from llm_client import Proxy, extract_json

FAMILY_MODELS = {
    "anthropic": "anthropic/claude-sonnet-5@default",
    "google": "google/gemini-3-flash-preview",
    "openai": "openai/gpt-5.4-nano-2026-03-17",
}

SYSTEM = "You rewrite source code while preserving observable behaviour exactly."

PROMPT = """Rewrite this {language} function as a semantic clone (Type-3 or Type-4).

Requirements:
- Same signature, same observable behaviour, same exceptions for the same inputs.
- Rename EVERY parameter, local variable, and loop variable. No identifier from the original body may survive.
- Change the statement structure: no line-for-line copy of the original body.
- Keep the rewrite within 1.5x the original line count.
- Change the control-flow shape when possible (early return, inverted guard, restructured loop, helper expression).
- Use only the standard library and names already visible to the function. Do not add imports, module-level definitions, comments, or tests.
- Do not call any function that did not already appear in the original body.

Return one JSON object and nothing else, starting with {{: {{"code": "<complete rewritten function source>"}}

Function:
```{language}
{text}
```"""


def rewrite_once(proxy: Proxy, family: str, language: str, text: str) -> tuple[str | None, str, dict]:
    model = FAMILY_MODELS[family]
    call = proxy.ask(
        model,
        PROMPT.format(language=language, text=text),
        max_tokens=3072,
        system=SYSTEM,
    )
    if call.error:
        return None, call.error, {"model": model}
    parsed = extract_json(call.text)
    if not parsed or not isinstance(parsed.get("code"), str):
        return None, "parse-error", {"model": model, "raw": call.text[:400]}
    return parsed["code"].strip(), "", {"model": model, "latency_ms": call.latency_ms,
                                        "prompt_tokens": call.prompt_tokens,
                                        "completion_tokens": call.completion_tokens}


def search_rewrite(proxy: Proxy, family: str, language: str, text: str, verify) -> tuple[str | None, dict]:
    """Try up to three generations; return the first that the verifier accepts."""
    trail = []
    for attempt in range(3):
        code, error, meta = rewrite_once(proxy, family, language, text)
        if code is None:
            trail.append({"attempt": attempt, "error": error, **meta})
            continue
        ok, reason = verify(code)
        trail.append({"attempt": attempt, "error": "" if ok else reason, **meta})
        if ok:
            return code, {"attempt": attempt, "trail": trail, **meta}
    return None, {"trail": trail}
