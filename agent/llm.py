"""NIM chat model and the one helper every LLM node uses.

call_llm is the silent-failure guard: empty text, unparseable JSON or an
exception is retried once, then reported as an error so the graph can route
to safe_reply instead of returning an empty answer.
"""

import json
import re
from functools import lru_cache


@lru_cache(maxsize=8)
def _llm(max_tokens: int, temperature: float = 0.2, judge: bool = False):
    """Primary chat model (plus backup on errors, if configured) for these settings.
    judge=True swaps the order: the larger backup model first, the primary only on
    errors. The G3a judge uses it so that it isn't the same model that wrote the answer."""
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    from app import config

    def make(model):
        # enable_thinking: False on EVERY call. Nemotron otherwise reasons until
        # the token budget runs out and returns "" with no error (see ingest).
        kwargs = {"model": model, "api_key": config.NVIDIA_API_KEY, "temperature": temperature,
                  "max_completion_tokens": max_tokens,
                  "model_kwargs": {"chat_template_kwargs": {"enable_thinking": False}}}
        if config.NIM_BASE_URL:
            kwargs["base_url"] = config.NIM_BASE_URL
        return ChatNVIDIA(**kwargs)

    order = [config.NIM_CHAT_MODEL, config.NIM_CHAT_MODEL_BACKUP]
    if judge:
        order.reverse()
    order = [m for m in order if m]
    llm = make(order[0])
    if len(order) > 1:
        # Fires on exceptions only. An empty string is NOT an exception,
        # which is why call_llm checks for it below.
        llm = llm.with_fallbacks([make(order[1])])
    return llm


def parse_json(text: str) -> dict | None:
    """First {...} object in the text, or None."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def call_llm(name: str, prompt: str, max_tokens: int, want_json: bool = False, judge: bool = False):
    """Return (result, None) on success or (None, "<name>: <reason> after retry").
    result is a dict when want_json, else non-empty text."""
    err = "unknown failure"
    for _ in range(2):  # one try + one retry
        try:
            # JSON calls are classifications: temperature 0 keeps them stable.
            llm = _llm(max_tokens, 0.0 if want_json else 0.2, judge)
            text = (llm.invoke(prompt).content or "").strip()
        except Exception as exc:  # network / model error
            err = f"error {type(exc).__name__}: {str(exc)[:100]}"
            continue
        if not text:
            err = "empty text"  # the silent failure: no exception, no content
            continue
        if not want_json:
            return text, None
        data = parse_json(text)
        if data is None:
            err = "unparseable JSON"
            continue
        return data, None
    return None, f"{name}: {err} after retry"
