"""Shared eval helpers: the LangSmith eval project, NIM chat calls with backoff,
JSONL row files (append + flush, resume-safe reads) and run metadata.

Import this module before anything that runs the agent: it points LangSmith at
the eval project for this process only (.env is not changed).
"""

import json
import os
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path

# In-process only: load_dotenv never overrides a var that is already set.
os.environ["LANGSMITH_PROJECT"] = "spoiler-shield-evals"

EVALS = Path(__file__).parent
RESULTS = EVALS / "results"
TESTSET = EVALS / "testset.jsonl"
BACKOFF = (5, 15, 45)  # seconds before retries 1, 2, 3
# Judge calls: the judge model's NIM queue rate-limits harder (overnight run 1
# crashed in scoring on a 429 after 5/15/45 s), so wait longer and pace calls.
JUDGE_BACKOFF = (30, 60, 120, 240)
JUDGE_PAUSE = 1.0  # seconds before every judge call
SHOWS = ("office", "friends", "succession")

# NIM rate limits, server errors and timeouts are worth retrying; anything else is not.
_RETRYABLE = re.compile(r"\b(429|50[0-4])\b|too many requests|timed? ?out|timeout|"
                        r"ConnectError|ConnectTimeout|RemoteProtocolError|ServerDisconnected",
                        re.I)


def is_retryable(err) -> bool:
    text = err if isinstance(err, str) else f"{type(err).__name__}: {err}"
    return bool(_RETRYABLE.search(text or ""))


def with_backoff(fn, sleep=time.sleep, waits=BACKOFF):
    """fn() with one retry per entry of waits (default 5, 15, 45 s) on retryable
    errors; re-raises the last one."""
    for wait in tuple(waits) + (None,):
        try:
            return fn()
        except Exception as exc:
            if wait is None or not is_retryable(exc):
                raise
            print(f"  retryable error ({type(exc).__name__}: {str(exc)[:80]}), retry in {wait}s",
                  flush=True)
            sleep(wait)


def judge_model() -> str:
    model = os.getenv("EVAL_JUDGE_MODEL")
    if not model:
        from dotenv import load_dotenv
        load_dotenv()
        model = os.getenv("EVAL_JUDGE_MODEL")
    if not model:
        raise RuntimeError("EVAL_JUDGE_MODEL is not set: add it to .env")
    return model


# Models that reason by default (and can return "" once the token budget is spent):
# Nemotron, and MiniMax (the eval judge). Others get no chat_template_kwargs.
THINKING_OFF = ("nvidia/", "minimaxai/")


@lru_cache(maxsize=16)
def chat_model(model: str, max_tokens: int, temperature: float):
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    from app import config

    kwargs = {"model": model, "api_key": config.NVIDIA_API_KEY, "temperature": temperature,
              "max_completion_tokens": max_tokens}
    if model.startswith(THINKING_OFF):
        kwargs["model_kwargs"] = {"chat_template_kwargs": {"enable_thinking": False}}
    if config.NIM_BASE_URL:
        kwargs["base_url"] = config.NIM_BASE_URL
    return ChatNVIDIA(**kwargs)


def chat(model: str, prompt: str, max_tokens: int, temperature: float = 0.0,
         waits=BACKOFF) -> str:
    """One NIM chat call with backoff. Returns the stripped text (may be "")."""
    llm = chat_model(model, max_tokens, temperature)
    return (with_backoff(lambda: llm.invoke(prompt).content, waits=waits) or "").strip()


def chat_json(model: str, prompt: str, max_tokens: int, waits=BACKOFF,
              pause: float = 0.0) -> dict | None:
    """chat() expecting a JSON object; one retry on empty/unparseable output, else None.
    pause = seconds to wait before each call (judge pacing)."""
    from agent.llm import parse_json

    for _ in range(2):
        time.sleep(pause)
        data = parse_json(chat(model, prompt, max_tokens, waits=waits))
        if data is not None:
            return data
    return None


def read_jsonl(path) -> list[dict]:
    """All parseable rows. A torn last line (process killed mid-write) is skipped."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def append_row(path, row: dict) -> None:
    """Append one row and flush it to disk, so a crash loses at most the row in progress."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        # A torn previous line has no newline: start on a fresh line so this row stays parseable.
        if f.tell() and not path.read_bytes().endswith(b"\n"):
            f.write("\n")
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def git_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=EVALS.parent,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ":!evals", ":!tests/test_evals.py"],
                               cwd=EVALS.parent, capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def model_names() -> dict:
    from app import config
    return {"chat": config.NIM_CHAT_MODEL, "backup": config.NIM_CHAT_MODEL_BACKUP,
            "embed": config.NIM_EMBED_MODEL, "judge": os.getenv("EVAL_JUDGE_MODEL")}


def load_testset(path=TESTSET) -> list[dict]:
    return read_jsonl(path)
