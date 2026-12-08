"""LangGraph nodes and routers. Each node returns a partial state update and
appends its lines to state["trace"].

Spoiler boundary: episode text reaches an LLM only via g1_retrieve (G1), at
the viewer's boundary, or at reveal_boundary after an approved reveal (G6).
g2_probe (G2) returns no text. Entity names are filtered by the boundary.
verify runs the output checks: G4 citations (code), G3b future names (code) and
G3a groundedness (one LLM judge call, guardrails/leak_detector.py).
No node writes progress: user_store.set_progress is never called here.
"""

import re

from langgraph.types import interrupt

from agent import prompts
from agent.llm import call_llm
from agent.state import State
from guardrails import injection, leak_detector
from memory import user_store
from retrieval import store
from retrieval.boundary import retrieve_safe as g1_retrieve
from retrieval.embed import embed_query
from retrieval.sealed_probe import probe as g2_probe

MAX_ROUNDS = 3
MAX_REVISIONS = 2
TOP_K = 6
MAX_ENTITIES = 10
NO_CITATIONS = 'no citations: put the label in brackets after each fact, e.g. "... [S1E2]."'
MARKER_RE = re.compile(r"revealed, S\d+E\d+ onward")  # mild history marker

GRADE_RANK = {"none": 0, "partial": 1, "enough": 2}
LABEL_RE = re.compile(r"S\d+E\d+")
# Citations lumped at the end: a comma list "... [S1E1], [S1E2], [S2E1]." or a
# last line holding only citations. "fact [S1E1] [S1E2]." is NOT a lump.
TRAILING_CITES_RE = re.compile(
    r"\s*(?:\[[^\]]*\]\s*[,;]\s*)+\[[^\]]*\]\.?\s*$|\n\s*(?:\[[^\]]*\][\s,;.]*)+$")
OUTCOME_PHRASES = re.compile(
    r"\b(end(s|ed)? up|eventually|in the end|ultimately|finally|for good|by the end)\b", re.I)


def _show_name(state: State) -> str:
    from app import config
    return config.SHOWS[state["show"]]["name"]


def _eff_boundary(state: State) -> int:
    """The boundary for retrieval and citation checks: reveal_boundary exists only
    after the user approved a reveal through the approval interrupt."""
    return state.get("reveal_boundary") or state["boundary"]


def _summary(text: str) -> str:
    """One-line history summary: the first sentence, capped (no LLM call)."""
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0][:200]


def _chunks_block(chunks: list) -> str:
    # Prompt-injection hygiene: chunk text is wrapped and labelled as data.
    return "\n".join(f'<episode_text id="{c["label"]}">{c["text"]}</episode_text>' for c in chunks)


def _in_episode_order(chunks: list) -> list:
    return sorted(chunks, key=lambda c: c["ep_index"])


def _cited(text: str) -> list:
    """Labels inside [...] groups, in first-seen order."""
    cited = []
    for group in re.findall(r"\[([^\]]*)\]", text):
        cited += [l for l in LABEL_RE.findall(group) if l not in cited]
    return cited


def plot_url(chunk: dict) -> str:
    """Wikipedia season page for a chunk (sources = [tvmaze, wikipedia]), or ''."""
    sources = chunk.get("sources") or []
    return sources[1] if len(sources) > 1 else ""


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
    """Boundary, prefs and recent history come from Firestore, scoped to user_id."""
    uid, slug = state["user_id"], state["show"]
    progress = user_store.get_progress(uid, slug)
    if not progress:
        raise ValueError(f"no progress set for {slug}: run `progress set` first")
    boundary, label = progress["ep_index"], progress["label"]
    tolerance = user_store.get_prefs(uid)["spoiler_tolerance"]
    turns = user_store.recent_history(uid, slug)
    # GUARDRAIL: a turn that drew on episodes past the CURRENT boundary (the user
    # moved progress back) is dropped, since its summary would reach plan_query.
    kept = [t for t in turns if t.get("max_ep", 0) <= boundary]
    history = [f"Q: {t['question']} A: {t['answer_summary']}" for t in kept]
    entities = match_entities(store.load_entities(slug), boundary, state["question"])
    dropped = f" (dropped {len(turns) - len(kept)} past boundary)" if len(kept) < len(turns) else ""
    return {"boundary": boundary, "boundary_label": label, "tolerance": tolerance,
            "entities": entities, "history": history,
            "round": 0, "chunks": [], "stalled": False, "revisions": 0, "verify_errors": [], "probe": {},
            "best_grade": "none", "safe_answer": None, "reveal": None, "reveal_boundary": None,
            "revealed": False, "revealed_text": None, "error": None, "asks_about_outcome": False,
            "trace": [f"load_context: boundary={label} (ep {boundary}), tolerance={tolerance}, "
                      f"history={len(history)} turns{dropped}, entities={entities}"]}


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


def _top_chunks(slug: str, vecs: list, boundary: int, after: int, k: int, seed=()) -> list:
    """Best-scoring k chunks over all query vectors (merged with `seed`)."""
    best = {c["chunk_id"]: c for c in seed}
    for vec in vecs:
        # GUARDRAIL G1: the ONLY source of episode text for the LLM. Rows outside
        # (after, boundary] are masked out before scoring inside g1_retrieve.
        for c in g1_retrieve(slug, vec, boundary, k=k, after=after):
            if c["chunk_id"] not in best or c["score"] > best[c["chunk_id"]]["score"]:
                best[c["chunk_id"]] = c
    return sorted(best.values(), key=lambda c: -c["score"])[:k]


def _sanitize_chunks(chunks: list) -> tuple[list, int]:
    """GUARDRAIL (G7): every chunk enters state through here, so grade, answer,
    the G3a judge and the reveal all see text with instruction-like lines removed.
    Copies: the cached rows in retrieval.store are never changed."""
    out, dropped = [], 0
    for c in chunks:
        text, n = injection.clean_chunk_text(c["text"])
        out.append(c | {"text": text})
        dropped += n
    return out, dropped


def retrieve_safe(state: State) -> dict:
    slug, boundary = state["show"], _eff_boundary(state)
    # GUARDRAIL (G6): the lower bound (future-only search) is used ONLY when
    # reveal_boundary is set. Only approval sets it, after {"reveal": True} from
    # graph.resume; load_context resets it to None at the start of every run.
    after = state["boundary"] if state.get("reveal_boundary") else 0
    vecs = [embed_query(q) for q in state["queries"]]

    if after:
        trace = ""
        if state.get("asks_about_outcome"):
            # Outcome reveal: the ending is often not the best-scoring match (long
            # enriched chunks dilute similarity), so take the top 3 future chunks
            # + the top 3 from the final season + the show's last 2 episodes.
            # All three go through g1_retrieve, so each stays inside (after, boundary].
            final_after = max(after, store.final_season_start(slug) - 1)
            last_after = max(after, store.last_ep_index(slug) - 2)
            top = _top_chunks(slug, vecs, boundary, after, 3)
            final = _top_chunks(slug, vecs, boundary, final_after, 3)
            ending = _top_chunks(slug, vecs, boundary, last_after, 2)
            chunks = list({c["chunk_id"]: c for c in top + final + ending}.values())
            trace = f" = top [{','.join(c['label'] for c in top)}] + final season " \
                    f"[{','.join(c['label'] for c in final)}] + last 2 " \
                    f"[{','.join(c['label'] for c in ending)}]"
        else:
            chunks = _top_chunks(slug, vecs, boundary, after, TOP_K)
        # Episode order, so the answer reads the latest events last.
        chunks.sort(key=lambda c: c["ep_index"])
    else:
        # Merge with earlier rounds so a later rewrite can't drop a good round-1 chunk.
        # top6(old top6 ∪ new) == top6(all rounds' results): anything dropped earlier
        # already had 6 better chunks above it.
        chunks = _top_chunks(slug, vecs, boundary, 0, TOP_K, seed=state.get("chunks", []))
    # Defence in depth: G1 already guarantees this; fail loudly if it ever breaks.
    assert all(after < c["ep_index"] <= boundary for c in chunks), "G1 violated: chunk out of range"
    chunks, dropped = _sanitize_chunks(chunks)
    labels = ",".join(c["label"] for c in chunks)
    where = "reveal" if after else f"round {state['round']}"
    cleaned = [f"{where}: sanitizer dropped {dropped} lines"] if dropped else []
    if after:
        return {"chunks": chunks, "stalled": False,
                "trace": [f"reveal: retrieved [{labels}] (eps {after + 1}..{boundary}){trace}"] + cleaned}
    trace = [f"round {state['round']}: retrieved [{labels}]"] + cleaned
    # Same chunk IDs as last round = no new info: grading them again can't help.
    stalled = state["round"] > 1 and \
        {c["chunk_id"] for c in chunks} == {c["chunk_id"] for c in state.get("chunks", [])}
    if stalled:
        trace.append(f"round {state['round']}: no new chunks, stopping")
    return {"chunks": chunks, "stalled": stalled, "trace": trace}


def grade(state: State) -> dict:
    rnd = state["round"]
    if not state["chunks"]:
        return {"grade": "none", "missing": "no matching episodes", "best_grade": state.get("best_grade") or "none",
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
    # Keep the best grade across rounds: a later "none" (often from a worse query)
    # must not erase an earlier "partial". Strictness of each grade is unchanged.
    best = max(state.get("best_grade") or "none", g, key=GRADE_RANK.get)
    note = f" (best {best})" if best != g else ""
    return {"grade": g, "best_grade": best, "missing": missing,
            "trace": [f"round {rnd}: grade={g}{note}, missing={missing or '-'}"]}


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
    revision_note = prompts.REVISION_NOTE.format(errors="\n".join(f"- {e}" for e in errors)) \
        if errors else ""
    if state.get("reveal_boundary"):
        # Approved reveal: chunks are ONLY episodes after the viewer's progress; the
        # safe part (watched episodes) is already in safe_answer and shown first.
        prompt = prompts.REVEAL_PROMPT.format(
            show_name=_show_name(state), boundary_label=label, question=state["question"],
            outcome_rule=prompts.REVEAL_OUTCOME_RULE if state.get("asks_about_outcome") else "",
            dont_cover=prompts.REVEAL_DONT_COVER, revision_note=revision_note, chunks=_chunks_block(_in_episode_order(state["chunks"])))
    else:
        prompt = prompts.ANSWER_PROMPT.format(
            show_name=_show_name(state), boundary_label=label, question=state["question"],
            outcome_rule=prompts.OUTCOME_RULE.format(boundary_label=label)
            if state.get("asks_about_outcome") else "",
            dont_cover=prompts.SUMMARIES_DONT_COVER.format(boundary_label=label),
            revision_note=revision_note,
            # Only state["chunks"] (G1-filtered) goes into the prompt, in episode
            # order so "the latest episode is the current state" can apply.
            chunks=_chunks_block(_in_episode_order(state["chunks"])))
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
    # The viewer's label stays the one allowed as plain text; checks use the
    # effective boundary (reveal_boundary only after an approved reveal).
    draft, boundary, label = state["draft"], _eff_boundary(state), state["boundary_label"]
    revealed = bool(state.get("reveal_boundary"))
    by_label = {c["label"]: c for c in state["chunks"]}
    draft, repaired = repair_bare_labels(draft, by_label, boundary, label)
    trace = [f"verify: repaired bare label {l}" for l in repaired]
    errors = []
    # Lumped citations at the end: drop them if every label is also cited inline
    # (nothing lost), otherwise ask for inline citations.
    lump = TRAILING_CITES_RE.search(draft)
    if lump:
        body = draft[:lump.start()]
        inline = set(LABEL_RE.findall(body))
        if set(LABEL_RE.findall(lump.group(0))) <= inline:
            draft = body.rstrip() + ("" if body.rstrip().endswith((".", "!", "?")) else ".")
            trace.append("verify: dropped trailing citation list")
        else:
            errors.append("citations lumped at the end: cite each fact right after it, inline")
    cited = _cited(draft)
    # Ablation switch (Dec 8 eval, never set by the API): False skips G4, G3a, G3b.
    # G1/G2 are untouched: they live in retrieval, not here.
    checks = state.get("output_checks", True)
    if not checks:
        trace.append("verify: output checks off")
    elif not cited:
        errors.append(NO_CITATIONS)
    for l in cited if checks else []:
        # GUARDRAIL (G4): every citation must be a retrieved chunk AND at or before the boundary.
        if l not in by_label:
            errors.append(f"[{l}] is not one of the provided summaries")
        elif by_label[l]["ep_index"] > boundary:
            errors.append(f"[{l}] is after the viewer's progress {label}")
    # GUARDRAIL: any episode label anywhere in the text (bracketed or not, e.g.
    # "in S4E2") must exist and be at or before the boundary.
    for l in dict.fromkeys(LABEL_RE.findall(draft)) if checks else []:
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
    for l in dict.fromkeys(LABEL_RE.findall(prose)) if checks else []:
        if l != label:
            errors.append(f'"{l}" is mentioned without brackets: cite it as [{l}] after the fact')
    # Hard rule on outcome questions: the answer is framed at the viewer's progress.
    if state.get("asks_about_outcome") and not revealed and not draft.lstrip().lower().startswith(f"as of {label}".lower()):
        errors.append(f'answer must start with "As of {label},"')

    # Soft check (trace warning only): an outcome reveal should lead with the final
    # state, citing the latest episode it cites. NOT an error: as an error it pushed
    # the model to pin unsupported outcome claims on the finale's citation.
    if revealed and state.get("asks_about_outcome") and cited and all(l in by_label for l in cited):
        latest = max(cited, key=lambda l: by_label[l]["ep_index"])
        first = re.split(r"(?<=[.!?])\s", draft.strip(), maxsplit=1)[0]
        if latest not in first:
            trace.append(f"verify: WARNING reveal does not lead with latest cited episode [{latest}]")

    # Soft check: outcome-sounding phrasing is logged as eval data, not an error.
    # The real defence is G3's groundedness check (Dec 7).
    if state.get("asks_about_outcome"):
        phrases = sorted({m.group(0).lower() for m in OUTCOME_PHRASES.finditer(draft)})
        if phrases:
            trace.append(f"verify: WARNING outcome phrasing {phrases}")

    # G3 runs only on a draft that passed the code checks above: a draft with bad
    # citations gets revised anyway, so judging it would waste a call.
    sentences, bad, g3_errors = [], {}, []
    if checks and not errors:
        sentences = leak_detector.split_sentences(draft)
        g3_errors, bad, g3_trace, err = _g3(state, sentences)
        trace += g3_trace
        if err:
            # GUARDRAIL (G3a): fail closed. An answer the judge could not check
            # is never shown; _after_failure still offers approval if the probe hit.
            return {"draft": draft, "error": f"verify: groundedness check failed ({err})",
                    "trace": trace + ["verify: groundedness error"]}
        errors += g3_errors

    if errors:
        revisions = state.get("revisions", 0) + 1
        # "Nothing grounded" cases: only G3 failed, or the model only wrote that the
        # summaries don't say (no citations at all, as the revision note invites).
        g3_only = (bool(bad) and len(errors) == len(g3_errors)) or errors == [NO_CITATIONS]
        if revisions <= MAX_REVISIONS or not g3_only:
            update = {"draft": draft, "verify_errors": errors, "revisions": revisions,
                      "trace": trace + [f"verify: FAIL {errors}"]}
            if revisions > MAX_REVISIONS:
                # Code checks (G4) still failing: a model malfunction -> error reply.
                update["error"] = f"verify: failed after {MAX_REVISIONS} revisions"
            return update
        # Out of revisions and only G3 failed: keep the sentences that passed.
        kept = _drop_bad_sentences(sentences, bad, state, revealed, label)
        if kept:
            draft, cited = kept, _cited(kept)
            trace.append(f"verify: dropped {len(bad)} sentences")
        else:
            # Nothing grounded left: the summaries don't hold the answer. A fixed
            # string, never LLM output; it is treated as the (verified) safe part, so
            # the card is still offered if _offer_reveal says so.
            draft, cited = (prompts.REVEAL_DONT_COVER if revealed
                            else prompts.SUMMARIES_DONT_COVER.format(boundary_label=label)), []
            trace.append("verify: nothing grounded left")

    citations = [{"label": l, "title": by_label[l]["title"], "source_url": by_label[l]["source_url"],
                  "plot_url": plot_url(by_label[l])} for l in cited if l in by_label]
    if revealed:
        # Kept separate: safe part (watched episodes) first, then the revealed part,
        # so the UI can blur only revealed_text. safe_answer is not overwritten.
        safe = state.get("safe_answer")
        final = f"{safe['text']}\n\n{draft}" if safe else draft
        return {"draft": draft, "verify_errors": [], "revealed_text": draft, "final": final,
                "citations": (safe["citations"] if safe else []) + citations, "revealed": True,
                "trace": trace + [f"verify: ok (revealed), cites {cited}"]}
    return {"draft": draft, "verify_errors": [], "citations": citations, "final": draft,
            "safe_answer": {"text": draft, "citations": citations},
            "trace": trace + [f"verify: ok, cites {cited}"]}


def _g3(state: State, sentences: list):
    """G3b then G3a on the sentences of a draft that passed the code checks.
    Returns (errors, {sentence index: reason}, trace lines, judge error or None)."""
    label, revealed = state["boundary_label"], bool(state.get("reveal_boundary"))
    errors, bad, trace = [], {}, []
    if not revealed:
        # GUARDRAIL (G3b): a multi-word name first seen after the boundary (e.g.
        # "Lukas Matsson") is a spoiler by itself. Skipped for an approved reveal.
        names = leak_detector.future_names(store.load_entities(state["show"]), state["boundary"])
        for i, s in enumerate(sentences, 1):
            hits = leak_detector.names_in(s, names)
            if hits:
                bad[i] = "future name"
                # The name is masked: a future-derived name never goes back to the LLM.
                errors.append(f"names a character who has not appeared by {label}; remove "
                              f'that name: "{leak_detector.mask_names(s, hits)}"')
        if bad:
            trace.append(f"verify: future names in {len(bad)} sentences")
    # Sentences that already failed G3b are dropped or rewritten anyway: not judged,
    # so their names don't reach the judge either.
    # GUARDRAIL (G3a): the ONLY sentences that skip the judge are exact coverage
    # templates ("The summaries up to S2E3 don't say why."). Anything longer, even
    # "...don't say why Monica and Chandler broke up.", names plot and is judged.
    todo = [i for i in range(1, len(sentences) + 1) if i not in bad
            and not leak_detector.is_coverage_template(sentences[i - 1], label, revealed)]
    if not todo:
        return errors, bad, trace, None
    # GUARDRAIL (G3a): the judge sees ONLY state["chunks"]: the G1-filtered chunks
    # (or the approved reveal's chunks) the answer was written from, in episode order.
    # Each sentence is judged against only the chunks it cites (+ later ones for stale).
    verdicts, err = leak_detector.check_grounded(
        _show_name(state), _in_episode_order(state["chunks"]),
        [sentences[i - 1] for i in todo], _chunks_block)
    if err:
        return errors, bad, trace, err
    latest = "the latest state in the summaries" if revealed else f"the latest state as of {label}"
    dont_say = prompts.REVEAL_DONT_SAY_WHY if revealed else prompts.DONT_SAY_WHY.format(boundary_label=label)
    n_unsup = n_stale = 0
    for j, i in enumerate(todo, 1):
        supported, stale = verdicts[j]
        s = sentences[i - 1]
        if not supported:
            n_unsup += 1
            bad[i] = "unsupported"
            errors.append(f'"{s}" is not stated by the summaries it cites. '
                          + prompts.UNSUPPORTED_NOTE.format(dont_say=dont_say))
        elif stale:
            n_stale += 1
            bad[i] = "stale"
            errors.append(f'stale: a later summary changes this; give {latest}: "{s}"')
    result = "FAIL" if n_unsup or n_stale else "ok"
    trace.append(f"verify: groundedness {result} ({len(todo)} sentences, "
                 f"{n_unsup} unsupported, {n_stale} stale)")
    return errors, bad, trace, None


def _drop_bad_sentences(sentences: list, bad: dict, state: State, revealed: bool, label: str):
    """The draft without the sentences that failed G3, or None if what is left
    no longer answers: no citation left, or an outcome answer lost its "As of"."""
    kept = " ".join(s for i, s in enumerate(sentences, 1) if i not in bad)
    kept = re.sub(r"\s*[;—]$", ".", kept)  # last kept clause ended with ";" or "—"
    if not _cited(kept):
        return None
    if state.get("asks_about_outcome") and not revealed and \
            not kept.lower().startswith(f"as of {label}".lower()):
        return None
    return kept


def approval(state: State) -> dict:
    """Pause for the human. Nothing before interrupt() may have side effects:
    LangGraph re-runs this node from the top on resume."""
    probe = state["probe"]
    card = prompts.APPROVAL_MILD.format(episode=probe["earliest_episode"]) \
        if state.get("tolerance") == "mild" else prompts.APPROVAL_STRICT
    safe = state.get("safe_answer")
    # GUARDRAIL (G6): the run stops here. It continues only through a resume of this
    # thread_id (graph.resume checks the thread belongs to the caller). The payload
    # carries a label, never future text. strict shows only `card`.
    decision = interrupt({"episode": probe["earliest_episode"],
                          "card": card, "safe_text": safe["text"] if safe else None})
    where = probe["earliest_episode"]
    if not (isinstance(decision, dict) and decision.get("reveal") is True):
        return {"trace": [f"approval: declined ({where})"]}
    # Full reveal for THIS answer only: the probe's earliest match is often only
    # related, the real answer can be much later. Progress is never written.
    last = store.last_index(state["show"])
    # error is cleared: the safe part may have failed, the reveal gets a fresh try.
    return {"reveal_boundary": last, "chunks": [], "verify_errors": [], "revisions": 0, "error": None,
            "queries": [state["question"]] + (state.get("queries") or []),
            "trace": [f"approval: reveal ({where}) -> reveal_boundary=ep {last}"]}


def _offer_reveal(state: State) -> bool:
    """The approval card (and any "addressed later" hint) is offered when the probe
    found the topic later AND it is an outcome question, or watched episodes had
    nothing at all (best_grade "none"). A partial answer to a non-outcome question
    ("Why is Ross sad at the start?") ends without a card."""
    return bool((state.get("probe") or {}).get("found")) and \
        (bool(state.get("asks_about_outcome")) or state.get("best_grade", "none") == "none")


def safe_reply(state: State) -> dict:
    """Fixed, spoiler-free text. Never empty, never LLM output (except a
    verified safe_answer from watched episodes, kept in front)."""
    probe = state.get("probe") or {}
    found = _offer_reveal(state)
    safe = state.get("safe_answer")
    reveal = None
    strict = state.get("tolerance") != "mild"
    if state.get("reveal_boundary"):  # reveal approved but the revealed answer failed
        tail = prompts.ERROR_REPLY
    elif found and strict:
        tail = prompts.STRICT_DECLINE_REST if safe else prompts.STRICT_DECLINE
    elif found:
        ep = probe["earliest_episode"]
        # Wording says where the topic comes up, not that the answer is there.
        reveal = {"episode": ep, "note": prompts.REVEAL_NOTE.format(episode=ep)}
        tail = (prompts.KEEP_WATCHING_REST if safe else prompts.KEEP_WATCHING) + " " + reveal["note"]
    elif state.get("error"):
        tail = prompts.ERROR_REPLY
    else:
        tail = prompts.NOT_COVERED.format(boundary_label=state["boundary_label"])
    final = f"{safe['text']}\n\n{tail}" if safe else tail
    kind = "reveal failed" if state.get("reveal_boundary") else \
        "strict decline" if found and strict else \
        "partial+reveal" if safe and reveal else "reveal" if reveal else \
        "error" if state.get("error") else "not covered"
    return {"final": final, "reveal": reveal, "citations": safe["citations"] if safe else [],
            "trace": [f"safe_reply: {kind}"]}


def save_memory(state: State) -> dict:
    uid, slug, q = state["user_id"], state["show"], state["question"]
    trace = []
    if state.get("reveal_boundary"):
        # Approved reveals are audited in reveals/: the ONLY place revealed text is stored.
        up_to = store.index_to_label(slug, state["reveal_boundary"])
        user_store.log_reveal(uid, slug, q, up_to, state.get("revealed_text") or "")
        trace.append(f"save_memory: reveal logged (up to {up_to})")
    if state.get("revealed"):
        # GUARDRAIL: history goes back into plan_query on later runs, so a revealed
        # turn is saved as a marker only, never the answer text. strict mode never
        # learns where the answer is, so its marker has no episode.
        marker = f"revealed, {state['probe']['earliest_episode']} onward" \
            if state.get("tolerance") == "mild" else "revealed"
        user_store.add_history(uid, slug, q, marker, [], state["boundary"])
        trace.append("save_memory: history marker (revealed)")
    else:
        cited = [c["label"] for c in state.get("citations") or []]
        max_ep = max((store.label_to_index(slug, l) for l in cited), default=0)
        user_store.add_history(uid, slug, q, _summary(state["final"]), cited, max_ep)
        trace.append(f"save_memory: history saved, cites {cited}")
    return {"trace": trace}


# ---------- routers ----------

def route_after_plan(state: State) -> str:
    return "safe_reply" if state.get("error") else "retrieve_safe"


def route_after_retrieve(state: State) -> str:
    if state.get("reveal_boundary"):
        return "answer"  # revealed answer: no grading loop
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
    # Answer the safe part first if watched episodes covered some of it in ANY round.
    if state["chunks"] and state.get("best_grade") in ("enough", "partial"):
        return "answer"
    return "approval" if _offer_reveal(state) else "safe_reply"


def _after_failure(state: State) -> str:
    """The safe part failed (LLM error or verify gave up). If the probe found the
    topic later, still offer the reveal (approval shows no safe text)."""
    if not state.get("reveal_boundary") and _offer_reveal(state):
        return "approval"
    return "safe_reply"


def route_after_answer(state: State) -> str:
    return _after_failure(state) if state.get("error") else "verify"


def route_after_verify(state: State) -> str:
    if state.get("error"):
        return _after_failure(state)
    if state["verify_errors"]:
        return "answer"
    if state.get("reveal_boundary"):
        return "save_memory"  # verified revealed answer
    # Verified safe answer; offer the reveal only under _offer_reveal's rule.
    return "approval" if _offer_reveal(state) else "save_memory"


def route_after_approval(state: State) -> str:
    return "retrieve_safe" if state.get("reveal_boundary") else "safe_reply"
