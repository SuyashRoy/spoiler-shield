"""G3 output guardrails, run by agent/nodes.py verify.

G3a (groundedness): one LLM judge call checks every answer sentence against the
chunks the answer was given; catches plot the model knows from training and
stale statuses. G3b (future names): a code check for multi-word names first
seen after the viewer's boundary.
"""

import re

from agent import prompts
from agent.llm import call_llm

_ABBREV = re.compile(r"\b(Mr|Mrs|Ms|Dr|St|Jr|Sr|vs)\.$")


def split_sentences(text: str) -> list[str]:
    """Answer text -> sentences. Citations at the start of a piece ("They meet.
    [S1E2] Then ...") and a split after an abbreviation ("Dr.") go back to the
    sentence before."""
    out = []
    for piece in re.split(r"(?<=[.!?])\s+", text.strip()):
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


def later_labels(sentence: str, chunks: list) -> list[str]:
    """Labels of the given chunks that come after the sentence's latest citation:
    the only summaries that can make it stale. Worked out in code so the judge
    (no thinking budget) doesn't have to compare every pair of summaries."""
    cited = [c["ep_index"] for c in chunks
             if re.search(rf"\[[^\]]*\b{c['label']}\b[^\]]*\]", sentence)]
    if not cited:
        return []
    return [c["label"] for c in chunks if c["ep_index"] > max(cited)]


def check_grounded(show_name: str, chunks: list, chunks_block: str, sentences: list[str]):
    """G3a judge. `chunks` are the chunks in `chunks_block`, in episode order.
    Returns ({index: (supported, stale)}, None) or (None, error). A sentence the
    judge skipped or answered with a non-boolean counts as unsupported (fail closed)."""
    rows = []
    for i, sent in enumerate(sentences, 1):
        # "cites" is worked out in code too: the judge must not miss an uncited sentence.
        cites = [l for l in dict.fromkeys(re.findall(r"S\d+E\d+", " ".join(re.findall(r"\[[^\]]*\]", sent))))]
        later = later_labels(sent, chunks)
        rows.append(f"{i}. {sent}\n   cites: {', '.join(cites) or '(none)'}; "
                    f"later summaries: {', '.join(later) or '(none)'}")
    prompt = prompts.GROUND_PROMPT.format(show_name=show_name, chunks=chunks_block,
                                          sentences="\n".join(rows))
    data, err = call_llm("groundedness", prompt, max_tokens=60 + 30 * len(sentences), want_json=True)
    if err:
        return None, err
    verdicts = {}
    for row in data.get("sentences") or []:
        if isinstance(row, dict) and isinstance(row.get("i"), int):
            verdicts[row["i"]] = (row.get("supported") is True, row.get("stale") is True)
    return {i: verdicts.get(i, (False, False)) for i in range(1, len(sentences) + 1)}, None
