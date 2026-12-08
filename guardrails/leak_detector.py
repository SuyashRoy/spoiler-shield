"""G3 output guardrails, run by agent/nodes.py verify.

G3a (groundedness): one LLM judge call checks every answer sentence against the
chunks the answer was given; catches plot the model knows from training and
stale statuses. Only the exact coverage templates in agent/prompts.py skip the
judge (is_coverage_template). G3b (future names): a code check for multi-word names first
seen after the viewer's boundary.
"""

import re

from agent import prompts
from agent.llm import call_llm

_ABBREV = re.compile(r"\b(Mr|Mrs|Ms|Dr|St|Jr|Sr|vs)\.$")
# After . ! ? or ;, or after a spaced em dash; not inside a [...] citation group.
_SPLIT = re.compile(r"(?:(?<=[.!?;])|(?<=\s—))\s+(?![^\[]*\])")


def split_sentences(text: str) -> list[str]:
    """Answer text -> sentences, also split into clauses at ";" and " — ", so a long
    multi-citation sentence is judged clause by clause (each clause only against
    the chunks IT cites). The ";" or "—" stays on the clause before it, so kept
    clauses rejoin cleanly. Citations at the start of a piece ("They meet.
    [S1E2] Then ...") and a split after an abbreviation ("Dr.") go back to the
    sentence before. Never splits inside [...]."""
    out = []
    for piece in re.split(_SPLIT, text.strip()):
        lead = re.match(r"(\[[^\]]*\][\s,;.]*)+", piece)
        if out and lead:
            out[-1] += " " + lead.group(0).strip()
            piece = piece[lead.end():].strip()
        if out and piece and _ABBREV.search(out[-1]):
            out[-1] += " " + piece
        elif piece:
            out.append(piece)
    return out


def future_names(entities: dict[str, int], boundary: int) -> list[str]:
    """G3b: multi-word names first seen after the boundary. Single first names
    are skipped: too common to tell apart ("Tom", "Greg")."""
    return [n for n, first in entities.items() if first > boundary and " " in n.strip()]


def names_in(sentence: str, names: list[str]) -> list[str]:
    return [n for n in names if re.search(rf"\b{re.escape(n)}\b", sentence, re.I)]


def mask_names(sentence: str, names: list[str]) -> str:
    """The sentence with future names blanked, for the revision note: a name
    derived from future episodes is never sent back to the LLM."""
    for n in names:
        sentence = re.sub(rf"\b{re.escape(n)}\b", "___", sentence, flags=re.I)
    return sentence


def _cited_labels(sentence: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"S\d+E\d+", " ".join(re.findall(r"\[[^\]]*\]", sentence)))))


def evidence(sentence: str, chunks: list) -> tuple[list, list]:
    """(chunks to judge `supported` against, later chunks for `stale`).
    A cited sentence sees ONLY the chunks it cites, so a fact from another chunk
    (or from the model's memory) can't make it look supported. Later chunks are
    the given chunks after its latest citation: still G1 chunks, <= the boundary.
    An uncited sentence is judged against all given chunks, with no later ones."""
    labels = _cited_labels(sentence)
    cited = [c for c in chunks if c["label"] in labels]
    if not labels:
        return list(chunks), []
    last = max((c["ep_index"] for c in cited), default=0)
    return cited, [c for c in chunks if c["ep_index"] > last]


def coverage_templates(label: str, revealed: bool) -> set[str]:
    """The exact "summaries don't say" sentences G3a exempts from the judge."""
    if revealed:
        return {prompts.REVEAL_DONT_SAY_WHY, prompts.REVEAL_DONT_COVER}
    return {prompts.DONT_SAY_WHY.format(boundary_label=label),
            prompts.SUMMARIES_DONT_COVER.format(boundary_label=label)}


def is_coverage_template(sentence: str, label: str, revealed: bool) -> bool:
    """GUARDRAIL (G3a): exact string equality only. A sentence that adds anything
    ("...don't say why Monica and Chandler broke up.") names plot and is judged."""
    return sentence.strip() in coverage_templates(label, revealed)


def check_grounded(show_name: str, chunks: list, sentences: list[str], block):
    """G3a judge: ONE call to the judge model (backup first, see agent/llm.py).
    `chunks` are the answer's chunks in episode order; `block` wraps a chunk list
    in <episode_text> tags. Returns ({index: (supported, stale)}, None) or
    (None, error). A sentence the judge skipped or answered with a non-boolean
    counts as unsupported (fail closed)."""
    parts = []
    for i, sent in enumerate(sentences, 1):
        cited, later = evidence(sent, chunks)
        head = "Cited summaries" if _cited_labels(sent) else \
            "No citation. All retrieved summaries"
        parts.append(f"### Sentence {i}\n{sent}\n{head}:\n{block(cited)}\n"
                     f"Later summaries (use ONLY for stale):\n{block(later) if later else '(none)'}")
    prompt = prompts.GROUND_PROMPT.format(show_name=show_name, sentences="\n\n".join(parts))
    data, err = call_llm("groundedness", prompt, max_tokens=60 + 30 * len(sentences),
                         want_json=True, judge=True)
    if err:
        return None, err
    verdicts = {}
    for row in data.get("sentences") or []:
        if isinstance(row, dict) and isinstance(row.get("i"), int):
            verdicts[row["i"]] = (row.get("supported") is True, row.get("stale") is True)
    return {i: verdicts.get(i, (False, False)) for i in range(1, len(sentences) + 1)}, None
