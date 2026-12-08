"""User-facing trace: an allowlist rewrite of the agent's trace lines.

The raw trace (kept in full in LangSmith) can hold plot knowledge from the
model's memory: grade's `missing` note, verify errors naming future labels,
LLM error text. The API returns only node names, round numbers, grades,
counts and verify outcomes. A line that matches no pattern below is DROPPED,
so a new or reworded node trace can't leak through unnoticed.
"""

import ast
import re

_LABELS = r"\[([^\]]*)\]"


def _count(group: str) -> int:
    """Number of episode labels in "S1E2,S1E3" or "'S1E2', 'S1E3'"."""
    return len(re.findall(r"S\d+E\d+", group))


def _len_repr(text: str) -> int | None:
    """Length of a Python list repr from the raw trace, or None if it isn't one."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None
    return len(value) if isinstance(value, list) else None


def _line(line: str, mild: bool) -> str | None:
    m = re.match(r"load_context: boundary=(\S+) \(ep \d+\), tolerance=(\w+), history=(\d+) turns.*?"
                 r"entities=(\[.*\])$", line)
    if m and _len_repr(m[4]) is not None:
        return (f"load_context: boundary={m[1]}, tolerance={m[2]}, history={m[3]} turns, "
                f"entities={_len_repr(m[4])}")
    m = re.match(r"(round \d+): plan_query -> (\d+) queries, outcome=(True|False)$", line)
    if m:
        return f"{m[1]}: plan_query -> {m[2]} queries, outcome={m[3]}"
    m = re.match(rf"(round \d+|reveal): retrieved {_LABELS}", line)
    if m:
        return f"{m[1]}: retrieved {_count(m[2])} chunks"
    m = re.match(r"(input_guard: flagged \(\d+ patterns\)|(round \d+|reveal): sanitizer dropped \d+ lines)$", line)
    if m:
        return m[0]
    m = re.match(r"(round \d+): no new chunks, stopping$", line)
    if m:
        return m[0]
    # GUARDRAIL: grade's `missing` note is model-written and can name future plot.
    m = re.match(r"(round \d+): grade=(enough|partial|none)( \(best (?:enough|partial|none)\))?", line)
    if m:
        return f"{m[1]}: grade={m[2]}{m[3] or ''}"
    m = re.match(r"sealed_probe: found=(True|False), earliest=(\S+)$", line)
    if m:
        # GUARDRAIL: strict mode never names the probe's future episode.
        return f"sealed_probe: found={m[1]}" + (f", earliest={m[2]}" if mild else "")
    m = re.match(r"answer: draft (\d+) chars( \(revision \d+\))?$", line)
    if m:
        return m[0]
    if line.startswith("verify: repaired bare label "):
        return "verify: repaired 1 label"
    if line == "verify: dropped trailing citation list":
        return line
    if line.startswith("verify: WARNING"):
        return "verify: warning"
    m = re.match(r"verify: FAIL (\[.*\])$", line)
    if m and _len_repr(m[1]) is not None:
        # GUARDRAIL: verify errors can quote hallucinated future labels; count only.
        return f"verify: FAIL ({_len_repr(m[1])} errors)"
    # G3 lines carry counts only; the sentences themselves stay in LangSmith.
    m = re.match(r"verify: (groundedness (?:ok|FAIL) \(\d+ sentences, \d+ unsupported, \d+ stale\)"
                 r"|future names in \d+ sentences|dropped \d+ sentences|nothing grounded left|groundedness error"
                 r"|output checks off)$", line)
    if m:
        return m[0]
    m = re.match(rf"verify: ok( \(revealed\))?, cites {_LABELS}$", line)
    if m:
        return f"verify: ok{m[1] or ''}, {_count(m[2])} citations"
    m = re.match(r"approval: (declined|reveal) \((S\d+E\d+)\)", line)
    if m:
        return f"approval: {m[1]}" + (f" ({m[2]})" if mild else "")
    m = re.match(r"safe_reply: ([a-z +]+)$", line)
    if m:
        return m[0]
    for kind in ("reveal logged", "history marker", "history saved"):
        if line.startswith(f"save_memory: {kind}"):
            return f"save_memory: {kind}"
    m = re.match(r"(round \d+|answer): \w+: ", line)  # call_llm failure text
    if m:
        return f"{m[1]}: error"
    return None


def sanitize_trace(lines: list, tolerance: str) -> list[str]:
    """Rewrite each known trace line to its safe form; drop unknown lines."""
    mild = tolerance == "mild"
    out = (_line(str(l), mild) for l in lines or [])
    return [l for l in out if l]
