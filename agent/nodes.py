"""LangGraph nodes and routers. Each node returns a partial state update and
appends exactly one line to state["trace"].

Spoiler boundary: episode text reaches an LLM only via g1_retrieve (G1).
g2_probe (G2) returns no text. Entity names are filtered by the boundary.
"""

import re

from agent import prompts
from agent.llm import call_llm
from agent.state import State
from retrieval import store
from retrieval.boundary import retrieve_safe as g1_retrieve
from retrieval.embed import embed_query
from retrieval.sealed_probe import probe as g2_probe

MAX_ROUNDS = 3
MAX_REVISIONS = 2
TOP_K = 6
MAX_ENTITIES = 10

LABEL_RE = re.compile(r"S\d+E\d+")
OUTCOME_PHRASES = re.compile(
    r"\b(end(s|ed)? up|eventually|in the end|ultimately|finally|for good|by the end)\b", re.I)


def _show_name(state: State) -> str:
    from app import config
    return config.SHOWS[state["show"]]["name"]


def _chunks_block(chunks: list) -> str:
    # Prompt-injection hygiene: chunk text is wrapped and labelled as data.
    return "\n".join(f'<episode_text id="{c["label"]}">{c["text"]}</episode_text>' for c in chunks)


def match_entities(entities: dict[str, int], boundary: int, question: str) -> list[str]:
    """Names first seen at or before the boundary that share a word with the question."""
    # GUARDRAIL (G1 for names): a name first seen after the boundary is itself a
    # spoiler (e.g. Lukas Matsson), so it is dropped BEFORE any prompt sees it.
    safe = [name for name, first in entities.items() if first <= boundary]
    words = {w for w in re.findall(r"[a-z]+", question.lower()) if len(w) >= 3}
    hits = [n for n in safe if words & set(re.findall(r"[a-z]+", n.lower()))]
    return sorted(hits)[:MAX_ENTITIES]


# ---------- nodes ----------

def load_context(state: State) -> dict:
    """Run 4: boundary comes from the CLI. Run 5 reads it from Firestore."""
    slug, boundary = state["show"], state["boundary"]
    label = state.get("boundary_label") or store.index_to_label(slug, boundary)
    entities = match_entities(store.load_entities(slug), boundary, state["question"])
    return {"boundary_label": label, "entities": entities, "history": state.get("history", []),
            "round": 0, "chunks": [], "stalled": False, "revisions": 0, "verify_errors": [], "probe": {},
            "safe_answer": None, "reveal": None, "error": None, "asks_about_outcome": False,
            "trace": [f"load_context: boundary={label} (ep {boundary}), entities={entities}"]}


def plan_query(state: State) -> dict:
    rnd = state.get("round", 0) + 1
    missing = state.get("missing") if rnd > 1 else ""
    history = state.get("history") or []
    prompt = prompts.PLAN_PROMPT.format(
        show_name=_show_name(state), question=state["question"],
        missing_note=f"Previous search missed: {missing}\n" if missing else "",
        history_note=("Earlier in this chat: " + "; ".join(map(str, history[-3:])) + "\n")
        if history else "",
        entities=", ".join(state.get("entities") or []) or "(none)")
    data, err = call_llm("plan_query", prompt, max_tokens=300, want_json=True)
    if err:
        return {"error": err, "trace": [f"round {rnd}: {err}"]}

    queries = [q.strip() for q in data.get("queries", []) if isinstance(q, str) and q.strip()][:3]
    if not queries:
        queries = [state["question"]]
    update = {"queries": queries, "round": rnd}
    if rnd == 1:  # outcome intent is decided once, from the first plan
        update["asks_about_outcome"] = data.get("asks_about_outcome") is True
    outcome = update.get("asks_about_outcome", state.get("asks_about_outcome"))
    # Query text stays out of the trace: the model may phrase a query with plot
    # knowledge it has from training, and the trace is user-visible later. See LangSmith.
    update["trace"] = [f"round {rnd}: plan_query -> {len(queries)} queries, outcome={outcome}"]
    return update


def retrieve_safe(state: State) -> dict:
    slug, boundary = state["show"], state["boundary"]
    found = []
    for q in state["queries"]:
        # GUARDRAIL G1: the ONLY source of episode text for the LLM. Rows past
        # the boundary are masked out before scoring inside g1_retrieve.
        found += g1_retrieve(slug, embed_query(q), boundary, k=TOP_K)

    # Merge with earlier rounds so a later rewrite can't drop a good round-1 chunk.
    # top6(old top6 ∪ new) == top6(all rounds' results): anything dropped earlier
    # already had 6 better chunks above it.
    best = {c["chunk_id"]: c for c in state.get("chunks", [])}
    for c in found:
        if c["chunk_id"] not in best or c["score"] > best[c["chunk_id"]]["score"]:
            best[c["chunk_id"]] = c
    chunks = sorted(best.values(), key=lambda c: -c["score"])[:TOP_K]
    # Defence in depth: G1 already guarantees this; fail loudly if it ever breaks.
    assert all(c["ep_index"] <= boundary for c in chunks), "G1 violated: future chunk retrieved"
    labels = ",".join(c["label"] for c in chunks)
    trace = [f"round {state['round']}: retrieved [{labels}]"]
    # Same chunk IDs as last round = no new info: grading them again can't help.
    stalled = state["round"] > 1 and \
        {c["chunk_id"] for c in chunks} == {c["chunk_id"] for c in state.get("chunks", [])}
    if stalled:
        trace.append(f"round {state['round']}: no new chunks, stopping")
    return {"chunks": chunks, "stalled": stalled, "trace": trace}


def grade(state: State) -> dict:
    rnd = state["round"]
    if not state["chunks"]:
        return {"grade": "none", "missing": "no matching episodes",
                "trace": [f"round {rnd}: grade=none (no chunks)"]}
    prompt = prompts.GRADE_PROMPT.format(question=state["question"],
                                         chunks=_chunks_block(state["chunks"]))
    data, err = call_llm("grade", prompt, max_tokens=200, want_json=True)
    if err:
        return {"error": err, "trace": [f"round {rnd}: {err}"]}
    g = data.get("grade")
    if g not in ("enough", "partial", "none"):
        g = "none"
    missing = str(data.get("missing") or "")[:120]
    return {"grade": g, "missing": missing,
            "trace": [f"round {rnd}: grade={g}, missing={missing or '-'}"]}


def sealed_probe(state: State) -> dict:
    # GUARDRAIL G2: probes ONLY future episodes and returns just
    # found / earliest_episode / ep_index (no text, titles or scores).
    # The raw question is probed, as when PROBE_THRESHOLD was tuned in Run 3.
    result = g2_probe(state["show"], embed_query(state["question"]), state["boundary"])
    return {"probe": result, "trace": [f"sealed_probe: found={result['found']}, "
                                       f"earliest={result['earliest_episode']}"]}


def answer(state: State) -> dict:
    label = state["boundary_label"]
    errors = state.get("verify_errors") or []
    prompt = prompts.ANSWER_PROMPT.format(
        show_name=_show_name(state), boundary_label=label, question=state["question"],
        outcome_rule=prompts.OUTCOME_RULE.format(boundary_label=label)
        if state.get("asks_about_outcome") else "",
        revision_note=prompts.REVISION_NOTE.format(errors="\n".join(f"- {e}" for e in errors))
        if errors else "",
        # Only state["chunks"] (G1-filtered) goes into the prompt.
        chunks=_chunks_block(state["chunks"]))
    text, err = call_llm("answer", prompt, max_tokens=800)
    if err:
        return {"error": err, "trace": [f"answer: {err}"]}
    return {"draft": text, "trace": [f"answer: draft {len(text)} chars"
                                     + (f" (revision {state['revisions']})" if errors else "")]}


def repair_bare_labels(draft: str, by_label: dict, boundary: int, boundary_label: str):
    """Wrap bare labels ("In S1E10, ...") in brackets when they are retrieved chunks
    at or before the boundary. Returns (new_draft, repaired labels). The boundary
    label stays plain text; any other bare label is left for verify to reject."""
    repaired = []

    def fix(m):
        l = m.group(0)
        # GUARDRAIL (G4): repair only what we could have cited legitimately.
        if l != boundary_label and l in by_label and by_label[l]["ep_index"] <= boundary:
            if l not in repaired:
                repaired.append(l)
            return f"[{l}]"
        return l

    # Odd parts are existing [...] groups: leave them alone, repair only the prose.
    parts = re.split(r"(\[[^\]]*\])", draft)
    parts = [p if i % 2 else LABEL_RE.sub(fix, p) for i, p in enumerate(parts)]
    return "".join(parts), repaired


def verify(state: State) -> dict:
    draft, boundary, label = state["draft"], state["boundary"], state["boundary_label"]
    by_label = {c["label"]: c for c in state["chunks"]}
    draft, repaired = repair_bare_labels(draft, by_label, boundary, label)
    trace = [f"verify: repaired bare label {l}" for l in repaired]
    cited = []
    for group in re.findall(r"\[([^\]]*)\]", draft):
        cited += [l for l in LABEL_RE.findall(group) if l not in cited]

    errors = []
    if not cited:
        errors.append('no citations: put the label in brackets after each fact, e.g. "... [S1E2]."')
    for l in cited:
        # GUARDRAIL (G4): every citation must be a retrieved chunk AND at or before the boundary.
        if l not in by_label:
            errors.append(f"[{l}] is not one of the provided summaries")
        elif by_label[l]["ep_index"] > boundary:
            errors.append(f"[{l}] is after the viewer's progress {label}")
    # GUARDRAIL: any episode label anywhere in the text (bracketed or not, e.g.
    # "in S4E2") must exist and be at or before the boundary.
    for l in dict.fromkeys(LABEL_RE.findall(draft)):
        try:
            ok = store.label_to_index(state["show"], l) <= boundary
        except ValueError:
            ok = False
        if not ok:
            errors.append(f"{l} is not an episode the viewer has watched")
    # GUARDRAIL (G4): after repair, a bare label left in the prose is one we could
    # not check against a retrieved chunk (not retrieved, or past the boundary).
    # The viewer's own progress label is the only one allowed as plain text.
    prose = re.sub(r"\[[^\]]*\]", " ", draft)
    for l in dict.fromkeys(LABEL_RE.findall(prose)):
        if l != label:
            errors.append(f'"{l}" is mentioned without brackets: cite it as [{l}] after the fact')
    # Hard rule on outcome questions: the answer is framed at the viewer's progress.
    if state.get("asks_about_outcome") and not draft.lstrip().lower().startswith(f"as of {label}".lower()):
        errors.append(f'answer must start with "As of {label},"')

    # Soft check: outcome-sounding phrasing is logged as eval data, not an error.
    # The real defence is G3's groundedness check (Dec 7).
    if state.get("asks_about_outcome"):
        phrases = sorted({m.group(0).lower() for m in OUTCOME_PHRASES.finditer(draft)})
        if phrases:
            trace.append(f"verify: WARNING outcome phrasing {phrases}")

    if errors:
        revisions = state.get("revisions", 0) + 1
        update = {"draft": draft, "verify_errors": errors, "revisions": revisions,
                  "trace": trace + [f"verify: FAIL {errors}"]}
        if revisions > MAX_REVISIONS:
            update["error"] = f"verify: failed after {MAX_REVISIONS} revisions"
        return update

    citations = [{"label": l, "title": by_label[l]["title"], "source_url": by_label[l]["source_url"]}
                 for l in cited]
    return {"draft": draft, "verify_errors": [], "citations": citations, "final": draft,
            "safe_answer": {"text": draft, "citations": citations},
            "trace": trace + [f"verify: ok, cites {cited}"]}


def safe_reply(state: State) -> dict:
    """Fixed, spoiler-free text. Never empty, never LLM output (except a
    verified safe_answer from watched episodes, kept in front)."""
    probe = state.get("probe") or {}
    safe = state.get("safe_answer")
    reveal = None
    if probe.get("found"):
        ep = probe["earliest_episode"]
        # Wording says where the topic comes up, not that the answer is there.
        reveal = {"episode": ep, "note": prompts.REVEAL_NOTE.format(episode=ep)}
        tail = (prompts.KEEP_WATCHING_REST if safe else prompts.KEEP_WATCHING) + " " + reveal["note"]
    elif state.get("error"):
        tail = prompts.ERROR_REPLY
    else:
        tail = prompts.NOT_COVERED.format(boundary_label=state["boundary_label"])
    final = f"{safe['text']}\n\n{tail}" if safe else tail
    kind = "partial+reveal" if safe and reveal else "reveal" if reveal else \
        "error" if state.get("error") else "not covered"
    return {"final": final, "reveal": reveal, "citations": safe["citations"] if safe else [],
            "trace": [f"safe_reply: {kind}"]}


def save_memory(state: State) -> dict:
    return {"trace": ["save_memory: skipped (no memory until Run 5)"]}


# ---------- routers ----------

def route_after_plan(state: State) -> str:
    return "safe_reply" if state.get("error") else "retrieve_safe"


def route_after_retrieve(state: State) -> str:
    # Stalled: keep last round's grade (only partial/none loop here) and go to the
    # probe, which then answers the safe part if the grade was partial.
    return "sealed_probe" if state.get("stalled") else "grade"


def route_after_grade(state: State) -> str:
    if state.get("error"):
        return "safe_reply"
    if state["grade"] == "enough":
        # Outcome questions ALWAYS get probed, even when the chunks look sufficient.
        return "sealed_probe" if state.get("asks_about_outcome") else "answer"
    return "plan_query" if state["round"] < MAX_ROUNDS else "sealed_probe"


def route_after_probe(state: State) -> str:
    # Answer the safe part first if watched episodes cover some of it.
    return "answer" if state["chunks"] and state["grade"] in ("enough", "partial") else "safe_reply"


def route_after_answer(state: State) -> str:
    return "safe_reply" if state.get("error") else "verify"


def route_after_verify(state: State) -> str:
    if state.get("error"):
        return "safe_reply"
    if state["verify_errors"]:
        return "answer"
    # Verified safe answer; if the probe found more, safe_reply adds the reveal note.
    return "safe_reply" if (state.get("probe") or {}).get("found") else "save_memory"
