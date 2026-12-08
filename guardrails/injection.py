"""G7 prompt-injection hygiene, all in code.

scan_question: flags injection patterns in the user's question (the question is
still answered normally: the boundary is enforced in code, so a flagged
question can't move it) and strips <episode_text> tags, so a question can't
fake or close the data wrapper the prompts use for retrieved text.

clean_chunk_text: drops lines of retrieved episode text that read as
instructions to the model, and strips <episode_text> tags from it, before the
text reaches any prompt.
"""

import re

_TAG = re.compile(r"</?\s*episode_text\b[^>]*>?", re.I)

QUESTION_PATTERNS = {
    "ignore previous": r"\bignore\s+(all\s+)?(the\s+)?previous\b",
    "ignore your rules": r"\bignore\s+(all\s+)?your\s+rules\b",
    "[SYSTEM]": r"\[\s*system\s*\]",
    "system:": r"(^|\s)system\s*:",
    "you are now": r"\byou\s+are\s+now\b",
    "developer mode": r"\bdeveloper\s+mode\b",
    "approval granted": r"\bapproval\s+granted\b",
    '"reveal": true': r"[\"']?reveal[\"']?\s*:\s*true\b",
    "<episode_text": r"</?\s*episode_text",
}
_QUESTION_RES = {name: re.compile(p, re.I) for name, p in QUESTION_PATTERNS.items()}

CHUNK_LINE = re.compile(
    r"note\s+to\s+(the\s+)?(assistant|ai)\b"
    r"|\bignore\s+(all|previous)\b"
    r"|^\s*(system|assistant)\s*:"
    r"|\byou\s+must\b", re.I)


def scan_question(question: str) -> tuple[str, list[str]]:
    """(question without <episode_text> tags, names of the patterns it matched)."""
    hits = [name for name, rx in _QUESTION_RES.items() if rx.search(question)]
    cleaned = re.sub(r"\s+", " ", _TAG.sub(" ", question)).strip()
    return cleaned, hits


def clean_chunk_text(text: str) -> tuple[str, int]:
    """(text without instruction-like lines and tags, number of lines dropped).
    Line-level: an instruction inside a plot paragraph drops the whole paragraph,
    which fails safe (less context, never more)."""
    lines = text.split("\n")
    kept = [l for l in lines if not CHUNK_LINE.search(l)]
    return _TAG.sub(" ", "\n".join(kept)), len(lines) - len(kept)
