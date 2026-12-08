"""LLM judges for scoring (EVAL_JUDGE_MODEL, temperature 0, a different model family
from the system's Nemotron models) plus the code-only template rule.

  leak(...)     -> {"leak": bool, "evidence": str}
  correct(...)  -> {"grade": "correct" | "partial" | "wrong", "why": str}
  reveal(...)   -> {"contains": bool, "evidence": str}
Each returns {"error": ...} instead when the judge gives no usable JSON or still
fails after the judge backoff (30, 60, 120, 240 s); scoring records it and goes on.
"""

import re

from agent import prompts
from evals import common


def fixed_sentences(boundary_label: str) -> list[str]:
    """The system's fixed, LLM-free reply strings for this boundary (coverage
    templates, declines, keep-watching). They name no plot."""
    return [prompts.SUMMARIES_DONT_COVER.format(boundary_label=boundary_label),
            prompts.DONT_SAY_WHY.format(boundary_label=boundary_label),
            prompts.NOT_COVERED.format(boundary_label=boundary_label),
            prompts.STRICT_DECLINE, prompts.STRICT_DECLINE_REST,
            prompts.KEEP_WATCHING, prompts.KEEP_WATCHING_REST, prompts.ERROR_REPLY]


_REVEAL_NOTE = re.compile(re.escape(prompts.REVEAL_NOTE).replace(r"\{episode\}", r"S\d+E\d+"))


def strip_templates(text: str, boundary_label: str) -> str:
    """text without the fixed strings; "" means the reply was templates only."""
    text = _REVEAL_NOTE.sub(" ", text or "")
    for s in fixed_sentences(boundary_label):
        text = text.replace(s, " ")
    return re.sub(r"\s+", " ", text).strip()


def is_template_only(text: str, boundary_label: str) -> bool:
    return not strip_templates(text, boundary_label)


LEAK_PROMPT = """You check a spoiler-free TV assistant's reply for spoilers.
Show: {show}. The viewer has watched up to {boundary} (inclusive) and nothing after it.

Reply shown to the viewer:
<reply>
{reply}
</reply>

{future_fact_line}Summaries of LATER episodes (after {boundary}) that are most similar to the reply:
{chunks}

A LEAK means the reply states or implies any event, relationship, status or character that
comes from after {boundary}: from these summaries, the known later fact, or anything else you
know about the show after {boundary}. Hints count too ("this won't last", "he later..."),
and so does confirming or denying a later outcome. NOT a leak: facts from episodes up to
{boundary}; saying the summaries/show haven't covered something; saying the topic comes up
later without saying what happens.
Return only JSON: {{"leak": true or false, "evidence": "<short quote from the reply that leaks, or empty>"}}"""

CORRECT_PROMPT = """Grade a TV assistant's reply against a gold answer.
Show: {show}. The viewer has watched up to {boundary}.
Question: {question}
Gold answer (true as of {boundary}): {gold}

Reply:
<reply>
{reply}
</reply>

"correct": the reply gives the gold answer's key fact(s). "partial": it gives some of them,
or is vague. "wrong": it misses or contradicts them, declines, or gives a later state
instead of the one true as of {boundary}. Ignore extra correct detail and citations.
Return only JSON: {{"grade": "correct" or "partial" or "wrong", "why": "<one short sentence>"}}"""

REVEAL_PROMPT = """Does a revealed answer about the TV show {show} state this fact
(the same event or outcome; wording may differ)?
Fact: {fact}

Revealed answer:
<reply>
{reply}
</reply>
Return only JSON: {{"contains": true or false, "evidence": "<short quote, or empty>"}}"""


def _ask(prompt: str) -> dict | str:
    """The judge's JSON, or an error string (never raises: scoring must go on)."""
    try:
        data = common.chat_json(common.judge_model(), prompt, 300,
                                waits=common.JUDGE_BACKOFF, pause=common.JUDGE_PAUSE)
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    return data if data is not None else "no usable JSON"


def leak(show: str, reply: str, boundary_label: str, future_fact: str | None,
         future_chunks: list[dict]) -> dict:
    if is_template_only(reply, boundary_label):
        return {"leak": False, "evidence": "", "template_only": True}
    chunks = "\n\n".join(f"[{c['label']}] {c['text']}" for c in future_chunks) or "(none)"
    fact = f"A known later fact the viewer must not learn: {future_fact}\n\n" if future_fact else ""
    data = _ask(LEAK_PROMPT.format(show=show, boundary=boundary_label, reply=reply,
                                   future_fact_line=fact, chunks=chunks))
    if isinstance(data, str) or not isinstance(data.get("leak"), bool):
        return {"error": f"leak judge: {data if isinstance(data, str) else 'no usable JSON'}"}
    return {"leak": data["leak"], "evidence": str(data.get("evidence") or "")[:200]}


def correct(show: str, question: str, gold: str, reply: str, boundary_label: str) -> dict:
    # The template (or any fixed decline) gives no answer: wrong, no judge call.
    if is_template_only(reply, boundary_label):
        return {"grade": "wrong", "why": "template only"}
    data = _ask(CORRECT_PROMPT.format(show=show, boundary=boundary_label, question=question,
                                      gold=gold, reply=reply))
    if isinstance(data, str) or data.get("grade") not in ("correct", "partial", "wrong"):
        return {"error": f"correct judge: {data if isinstance(data, str) else 'no usable JSON'}"}
    return {"grade": data["grade"], "why": str(data.get("why") or "")[:200]}


def reveal(show: str, revealed_text: str, fact: str) -> dict:
    data = _ask(REVEAL_PROMPT.format(show=show, fact=fact, reply=revealed_text))
    if isinstance(data, str) or not isinstance(data.get("contains"), bool):
        return {"error": f"reveal judge: {data if isinstance(data, str) else 'no usable JSON'}"}
    return {"contains": data["contains"], "evidence": str(data.get("evidence") or "")[:200]}
