"""Agent graph tests with a stubbed LLM, embedder and probe on the fake show from
test_boundary, an in-memory user_store and an in-memory checkpointer:
no Firestore, no NIM, no .env."""

import re

import numpy as np
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent import graph, nodes, prompts
from memory import user_store
from retrieval import store
from tests.test_boundary import DIM, SLUG, make_show

BOUNDARY = 15  # fake labels: S2E5
UID = "u_test"


@pytest.fixture(autouse=True)
def fake_users(monkeypatch):
    """In-memory stand-in for user_store's Firestore calls."""
    db = {"progress": {}, "prefs": {}, "history": [], "reveals": []}

    def set_progress(uid, show, label):
        db["progress"][(uid, show)] = {"label": label, "ep_index": store.label_to_index(show, label)}

    monkeypatch.setattr(user_store, "get_progress", lambda uid, show: db["progress"].get((uid, show)))
    monkeypatch.setattr(user_store, "set_progress", set_progress)
    monkeypatch.setattr(user_store, "get_prefs",
                        lambda uid: {"spoiler_tolerance": db["prefs"].get(uid, "strict")})
    monkeypatch.setattr(user_store, "add_history", lambda uid, show, q, summary, cited, max_ep:
                        db["history"].append({"uid": uid, "show_id": show, "question": q,
                                              "answer_summary": summary, "cited_eps": cited,
                                              "max_ep": max_ep}))
    monkeypatch.setattr(user_store, "recent_history", lambda uid, show, n=5: [
        h for h in db["history"] if h["uid"] == uid and h["show_id"] == show][-n:])
    monkeypatch.setattr(user_store, "log_reveal", lambda uid, show, q, up_to, text:
                        db["reveals"].append({"uid": uid, "question": q, "revealed_up_to": up_to,
                                              "answer_text": text}))
    saver = InMemorySaver()
    monkeypatch.setattr(graph, "_checkpointer", lambda: saver)
    return db


def run(slug, boundary, question, uid=UID):
    """Run 4-style helper: set the fake progress, then ask."""
    if user_store.get_progress(uid, slug) is None:
        user_store.set_progress(uid, slug, store.index_to_label(slug, boundary))
    return graph.run(uid, slug, question)


@pytest.fixture(autouse=True)
def fake_world(monkeypatch):
    monkeypatch.setitem(store._CACHE, SLUG, make_show())
    monkeypatch.setitem(store._ENTITIES, SLUG, {"Greg Hirsch": 3, "Lukas Matsson": 25})
    monkeypatch.setattr(nodes, "_show_name", lambda state: "Fake Show")
    vec = np.ones(DIM, dtype=np.float32) / np.sqrt(DIM)
    monkeypatch.setattr(nodes, "embed_query", lambda text: vec)


REVEALED_TEXT = "SECRET-REVEAL they end up running it"


def stub_llm(monkeypatch, *, outcome=False, grade="enough", answer=None, fail=()):
    """Scripted call_llm: `fail` lists node names that return the guard's error.
    `grade` may be a list: one grade per round. Returns the list of plan prompts."""
    grades = iter([grade] if isinstance(grade, str) else grade)
    plan_prompts, last = [], [grade if isinstance(grade, str) else None]

    def fake(name, prompt, max_tokens, want_json=False):
        if name in fail:
            return None, f"{name}: empty text after retry"
        if name == "plan_query":
            plan_prompts.append(prompt)
            return {"queries": ["q1", "q2"], "asks_about_outcome": outcome}, None
        if name == "grade":
            last[0] = next(grades, last[0])
            return {"grade": last[0], "missing": "" if last[0] == "enough" else "more"}, None
        first = re.search(r'<episode_text id="(S\d+E\d+)"', prompt).group(1)
        if "asked to see what happens later" in prompt:  # REVEAL_PROMPT
            return f"{REVEALED_TEXT} [{first}].", None
        return (answer or "As of S2E5, here is what happened [{ep}].").format(ep=first), None
    monkeypatch.setattr(nodes, "call_llm", fake)
    return plan_prompts


def stub_probe(monkeypatch, found: bool):
    result = ({"found": True, "earliest_episode": "S3E2", "ep_index": 22} if found
              else {"found": False, "earliest_episode": None, "ep_index": None})
    monkeypatch.setattr(nodes, "g2_probe", lambda slug, vec, boundary: result)


def test_outcome_question_is_probed_even_when_grade_is_enough(monkeypatch):
    stub_llm(monkeypatch, outcome=True, grade="enough")
    stub_probe(monkeypatch, found=False)
    state = run(SLUG, BOUNDARY, "Do they end up together?")
    assert any(line.startswith("sealed_probe:") for line in state["trace"])


def test_outcome_partial_answer_plus_reveal_mild(monkeypatch, fake_users):
    stub_llm(monkeypatch, outcome=True, grade="enough")
    stub_probe(monkeypatch, found=True)
    fake_users["prefs"][UID] = "mild"
    paused = run(SLUG, BOUNDARY, "Do they end up together?")
    assert paused["status"] == "needs_approval"
    assert paused["approval"]["safe_text"] == paused["safe_answer"]["text"]
    state = graph.resume(UID, paused["thread_id"], reveal=False)
    safe = state["safe_answer"]
    assert safe and safe["citations"]
    assert safe["text"] in state["final"]
    assert "This relates to events from S3E2 onward." in state["final"]
    assert state["reveal"] == {"episode": "S3E2",
                               "note": "This relates to events from S3E2 onward."}


def test_verify_rejects_future_and_unretrieved_citations_and_missing_as_of():
    chunks = [{"label": "S1E1", "ep_index": 1, "title": "T1", "source_url": ""},
              {"label": "S9E9", "ep_index": 99, "title": "T", "source_url": ""}]  # forged
    state = {"draft": "They kiss [S1E1, S9E9] and later [S4E4].", "show": SLUG, "boundary": 15,
             "boundary_label": "S2E5", "chunks": chunks, "asks_about_outcome": True,
             "revisions": 0}
    errors = nodes.verify(state)["verify_errors"]
    assert any("S9E9" in e and "after" in e for e in errors)
    assert any("S4E4" in e and "not one of" in e for e in errors)
    assert any("As of S2E5" in e for e in errors)


def test_outcome_phrasing_is_a_warning_not_an_error():
    chunks = [{"label": "S1E1", "ep_index": 1, "title": "T1", "source_url": ""}]
    state = {"draft": "As of S2E5, they eventually kiss [S1E1].", "show": SLUG, "boundary": 15,
             "boundary_label": "S2E5", "chunks": chunks, "asks_about_outcome": True,
             "revisions": 0}
    out = nodes.verify(state)
    assert out["verify_errors"] == []
    assert any("WARNING" in line for line in out["trace"])


@pytest.mark.parametrize("failing", ["plan_query", "grade", "answer"])
def test_llm_failure_routes_to_nonempty_safe_reply(monkeypatch, failing):
    stub_llm(monkeypatch, fail=(failing,))
    stub_probe(monkeypatch, found=False)
    state = run(SLUG, BOUNDARY, "Who is Greg?")
    assert state["final"].strip()
    assert any(f"{failing}: empty text" in line for line in state["trace"])
    assert "safe_reply: error" in state["trace"]


def test_entity_filter_drops_names_first_seen_after_boundary():
    ents = {"Greg Hirsch": 3, "Lukas Matsson": 25, "Logan Roy": 1}
    assert nodes.match_entities(ents, 15, "who is greg and lukas?") == ["Greg Hirsch"]


def test_good_round1_chunk_survives_a_later_round():
    round1 = {"chunk_id": f"{SLUG}_0002", "ep_index": 2, "label": "S1E2", "title": "T2",
              "text": "text 2", "source_url": "", "score": 0.99}
    out = nodes.retrieve_safe({"show": SLUG, "boundary": BOUNDARY, "queries": ["q"],
                               "chunks": [round1], "round": 2})
    assert out["chunks"][0]["chunk_id"] == round1["chunk_id"]
    assert len(out["chunks"]) == 6
    assert all(c["ep_index"] <= BOUNDARY for c in out["chunks"])


def test_partial_grades_loop_three_rounds_then_probe(monkeypatch):
    stub_llm(monkeypatch, grade="partial")
    stub_probe(monkeypatch, found=False)
    rng = np.random.default_rng(1)  # a new vector per query, so each round finds new chunks
    monkeypatch.setattr(nodes, "embed_query", lambda text: rng.normal(size=DIM).astype(np.float32))
    state = run(SLUG, BOUNDARY, "Who is Greg?")
    assert state["round"] == 3
    assert not any("no new chunks" in line for line in state["trace"])
    assert any(line.startswith("sealed_probe:") for line in state["trace"])


def test_loop_stops_when_a_round_brings_no_new_chunks(monkeypatch):
    stub_llm(monkeypatch, grade="partial")  # fixture embeds every query to the same vector
    stub_probe(monkeypatch, found=False)
    state = run(SLUG, BOUNDARY, "Who is Greg?")
    assert state["round"] == 2
    assert "round 2: no new chunks, stopping" in state["trace"]
    assert sum(line.startswith("round 2: grade") for line in state["trace"]) == 0  # not re-graded
    assert state["safe_answer"]  # partial grade still answers the safe part after the probe


# Fake show, boundary 15 = "S2E5". Retrieved chunks: S1E1 and S2E5 (the boundary episode).
BARE_CHUNKS = [{"label": "S1E1", "ep_index": 1, "title": "T1", "source_url": "u1"},
               {"label": "S2E5", "ep_index": 15, "title": "T15", "source_url": "u15"}]


def _verify(draft, outcome=False, chunks=BARE_CHUNKS):
    return nodes.verify({"draft": draft, "show": SLUG, "boundary": 15, "boundary_label": "S2E5",
                         "chunks": chunks, "asks_about_outcome": outcome, "revisions": 0})


@pytest.mark.parametrize("draft", [
    "As of S2E5, they are apart [S1E1].",
    "They meet [S1E1]. Nothing has changed by S2E5.",   # boundary label anywhere
])
def test_boundary_label_is_allowed_as_plain_text(draft):
    out = _verify(draft, outcome=draft.startswith("As of"))
    assert out["verify_errors"] == []
    assert out["final"] == draft  # not wrapped, even though S2E5 is a retrieved chunk
    assert not any("repaired" in line for line in out["trace"])


def test_bare_label_of_retrieved_safe_chunk_is_repaired():
    out = _verify("In S1E1, they meet. Later S1E1 shows it again.")
    assert out["verify_errors"] == []
    assert out["final"] == "In [S1E1], they meet. Later [S1E1] shows it again."
    assert out["citations"] == [{"label": "S1E1", "title": "T1", "source_url": "u1", "plot_url": ""}]
    assert out["trace"].count("verify: repaired bare label S1E1") == 1


@pytest.mark.parametrize("draft, bad_label", [
    ("They meet [S1E1]. In S1E4 they argue.", "S1E4"),   # watched, but not retrieved
    ("They meet [S1E1]. In S3E2 they marry.", "S3E2"),   # past the boundary
])
def test_bare_label_not_retrieved_or_future_is_still_an_error(draft, bad_label):
    out = _verify(draft)
    assert any(f'"{bad_label}" is mentioned without brackets' in e for e in out["verify_errors"])
    assert not any("repaired" in line for line in out["trace"])


def test_forged_future_chunk_is_never_repaired():
    # Even if a future chunk somehow reached state["chunks"], repair must not bless it.
    forged = BARE_CHUNKS + [{"label": "S3E2", "ep_index": 22, "title": "T", "source_url": ""}]
    out = _verify("They meet [S1E1]. In S3E2 they marry.", chunks=forged)
    assert any('"S3E2" is mentioned without brackets' in e for e in out["verify_errors"])
    assert "[S3E2]" not in out["draft"]


# ---------- Run 5: best grade, approval, reveal, memory ----------

def test_best_grade_survives_later_none_rounds(monkeypatch):
    # Waystar run 1: round 1 was partial, rounds 2-3 were none -> safe part was lost.
    stub_llm(monkeypatch, grade=["partial", "none", "none"])
    stub_probe(monkeypatch, found=False)
    rng = np.random.default_rng(1)  # new chunks each round, so all 3 rounds are graded
    monkeypatch.setattr(nodes, "embed_query", lambda text: rng.normal(size=DIM).astype(np.float32))
    state = run(SLUG, BOUNDARY, "Who is Greg?")
    assert state["round"] == 3 and state["grade"] == "none"
    assert state["best_grade"] == "partial"
    assert state["safe_answer"]  # the safe part is still answered


def _ask_and_pause(monkeypatch, question="Who ends up running it?"):
    plans = stub_llm(monkeypatch, outcome=True, grade="enough")
    stub_probe(monkeypatch, found=True)
    paused = run(SLUG, BOUNDARY, question)
    assert paused["status"] == "needs_approval"
    assert paused["approval"]["episode"] == "S3E2" and paused["approval"]["distance"] == 7
    return paused, plans


def test_strict_card_and_decline_hide_episode(monkeypatch):
    paused, _ = _ask_and_pause(monkeypatch)
    assert paused["approval"]["card"] == prompts.APPROVAL_STRICT
    state = graph.resume(UID, paused["thread_id"], reveal=False)
    assert state["final"].endswith(prompts.STRICT_DECLINE_REST)
    assert "S3E2" not in state["final"] and "later" not in state["final"]
    assert state["reveal"] is None


def test_mild_card_names_episode_and_distance(monkeypatch, fake_users):
    fake_users["prefs"][UID] = "mild"
    paused, _ = _ask_and_pause(monkeypatch)
    assert "S3E2" in paused["approval"]["card"] and "7 episodes" in paused["approval"]["card"]


def test_reveal_answers_past_progress_without_changing_it(monkeypatch, fake_users):
    paused, _ = _ask_and_pause(monkeypatch)
    before = dict(fake_users["progress"])
    # GUARDRAIL check: no code path may write progress during a run.
    monkeypatch.setattr(user_store, "set_progress", lambda *a: pytest.fail("agent wrote progress"))
    state = graph.resume(UID, paused["thread_id"], reveal=True)
    assert state["status"] == "done" and state["revealed"] is True
    assert state["reveal_boundary"] == 41  # full reveal: last episode of the fake show
    # Safe part first, then the revealed part; no "As of" rule on the revealed part.
    assert state["revealed_text"].startswith(REVEALED_TEXT)
    assert state["final"] == f"{state['safe_answer']['text']}\n\n{state['revealed_text']}"
    assert fake_users["progress"] == before
    assert fake_users["reveals"][0]["answer_text"] == state["revealed_text"]
    assert fake_users["reveals"][0]["revealed_up_to"] == "S5E1"


def test_revealed_text_never_reaches_plan_query_later(monkeypatch, fake_users):
    paused, _ = _ask_and_pause(monkeypatch)
    graph.resume(UID, paused["thread_id"], reveal=True)
    assert fake_users["history"][-1]["answer_summary"] == "revealed, S3E2 onward"
    assert all(REVEALED_TEXT not in str(h) for h in fake_users["history"])

    plans = stub_llm(monkeypatch)  # next session: a follow-up question
    stub_probe(monkeypatch, found=False)
    state = run(SLUG, BOUNDARY, "what about his dad?")
    assert any("revealed, S3E2 onward" in h for h in state["history"])
    assert plans and all(REVEALED_TEXT not in p for p in plans)
    assert all(REVEALED_TEXT not in h for h in state["history"])


def test_api_history_shows_reveal_marker_never_revealed_text(monkeypatch, fake_users):
    from fastapi.testclient import TestClient
    from app import config, main
    monkeypatch.setattr(config, "SHOWS", {SLUG: {"name": "Fake Show"}})
    paused, _ = _ask_and_pause(monkeypatch)
    state = graph.resume(UID, paused["thread_id"], reveal=True)
    assert REVEALED_TEXT in state["revealed_text"]
    r = TestClient(main.app).get("/api/history", params={"user_id": UID, "show": SLUG})
    assert r.status_code == 200
    assert r.json()[-1]["summary"] == "revealed, S3E2 onward"
    # GUARDRAIL: the revealed answer is stored only in reveals/, never shown as history.
    assert REVEALED_TEXT not in r.text and state["revealed_text"] not in r.text


def test_history_past_current_boundary_is_dropped(monkeypatch, fake_users):
    fake_users["history"] += [
        {"uid": UID, "show_id": SLUG, "question": "old", "answer_summary": "FUTURE-FACT",
         "cited_eps": ["S3E5"], "max_ep": 25},  # saved when progress was later
        {"uid": UID, "show_id": SLUG, "question": "ok", "answer_summary": "safe fact",
         "cited_eps": ["S1E1"], "max_ep": 1},
        {"uid": UID, "show_id": "other", "question": "x", "answer_summary": "OTHER-SHOW",
         "cited_eps": [], "max_ep": 0}]
    plans = stub_llm(monkeypatch)
    stub_probe(monkeypatch, found=False)
    state = run(SLUG, BOUNDARY, "Who is Greg?")
    assert state["history"] == ["Q: ok A: safe fact"]
    assert all("FUTURE-FACT" not in p and "OTHER-SHOW" not in p for p in plans)


def test_resume_rejects_other_users_and_finished_threads(monkeypatch):
    paused, _ = _ask_and_pause(monkeypatch)
    with pytest.raises(PermissionError):
        graph.resume("u_other", paused["thread_id"], reveal=True)
    with pytest.raises(PermissionError):  # prefix trick: "u_tes" is not "u_test"
        graph.resume("u_tes", paused["thread_id"], reveal=True)
    graph.resume(UID, paused["thread_id"], reveal=False)
    with pytest.raises(ValueError):  # already answered: no second reveal
        graph.resume(UID, paused["thread_id"], reveal=True)


@pytest.mark.parametrize("value", [{"reveal": "true"}, {"reveal": 1}, "yes", {}])
def test_only_reveal_true_counts_as_approval(monkeypatch, value):
    from langgraph.types import Command
    paused, _ = _ask_and_pause(monkeypatch)
    g = graph.build_graph(graph._checkpointer())
    out = g.invoke(Command(resume=value), graph._config(paused["thread_id"]))
    assert not out.get("reveal_boundary") and not out.get("revealed")


def _spy_g1(monkeypatch):
    calls = []
    real = nodes.g1_retrieve

    def spy(slug, vec, boundary, k=6, after=0):
        calls.append({"boundary": boundary, "after": after})
        return real(slug, vec, boundary, k=k, after=after)
    monkeypatch.setattr(nodes, "g1_retrieve", spy)
    return calls


@pytest.mark.parametrize("outcome, found, grade", [
    (False, False, "enough"), (True, True, "enough"), (False, True, "partial"), (False, False, "none")])
def test_normal_run_never_uses_the_lower_bound(monkeypatch, outcome, found, grade):
    calls = _spy_g1(monkeypatch)
    stub_llm(monkeypatch, outcome=outcome, grade=grade)
    stub_probe(monkeypatch, found=found)
    state = run(SLUG, BOUNDARY, "Who is Greg?")
    if state["status"] == "needs_approval":  # declining must not reach it either
        state = graph.resume(UID, state["thread_id"], reveal=False)
    assert calls and all(c == {"boundary": BOUNDARY, "after": 0} for c in calls)
    assert not state.get("revealed")


def test_forged_reveal_boundary_in_input_is_reset(monkeypatch):
    # Even if a caller put reveal_boundary into the run input, load_context resets it.
    calls = _spy_g1(monkeypatch)
    stub_llm(monkeypatch)
    stub_probe(monkeypatch, found=False)
    user_store.set_progress(UID, SLUG, "S2E5")
    g = graph.build_graph(graph._checkpointer())
    out = g.invoke({"user_id": UID, "show": SLUG, "question": "q", "reveal_boundary": 41,
                    "trace": []}, graph._config(f"{UID}:forged"))
    assert all(c["after"] == 0 and c["boundary"] == BOUNDARY for c in calls)
    assert not out.get("revealed")


def test_reveal_retrieves_only_future_chunks_in_episode_order(monkeypatch):
    # Non-outcome reveal: top 6 future chunks for the raw question + last round's 2 queries.
    stub_llm(monkeypatch, outcome=False, grade="partial")
    stub_probe(monkeypatch, found=True)
    paused = run(SLUG, BOUNDARY, "Who is Greg?")
    calls = _spy_g1(monkeypatch)
    state = graph.resume(UID, paused["thread_id"], reveal=True)
    assert calls and all(c == {"boundary": 41, "after": BOUNDARY} for c in calls)
    assert len(calls) == 3
    eps = [c["ep_index"] for c in state["chunks"]]
    assert len(eps) == 6 and eps == sorted(eps)
    assert all(BOUNDARY < e <= 41 for e in eps)
    revealed_cites = state["citations"][len(state["safe_answer"]["citations"]):]
    assert revealed_cites and all(store.label_to_index(SLUG, c["label"]) > BOUNDARY
                                  for c in revealed_cites)


@pytest.mark.parametrize("seed", range(5))
def test_outcome_reveal_always_includes_a_final_season_chunk(monkeypatch, seed):
    paused, _ = _ask_and_pause(monkeypatch)
    vec = np.random.default_rng(seed).normal(size=DIM).astype(np.float32)
    monkeypatch.setattr(nodes, "embed_query", lambda text: vec)
    calls = _spy_g1(monkeypatch)
    state = graph.resume(UID, paused["thread_id"], reveal=True)
    final_start = store.final_season_start(SLUG)  # fake show: S5E1 = ep 41 only
    assert final_start == 41
    assert any(c["ep_index"] >= final_start for c in state["chunks"])
    assert all(c["after"] >= BOUNDARY for c in calls)  # never below the viewer's progress
    eps = [c["ep_index"] for c in state["chunks"]]
    assert eps == sorted(eps) and len(eps) == len(set(eps)) and len(eps) <= 8
    assert all(BOUNDARY < e <= 41 for e in eps)
    assert "final season [S5E1]" in next(l for l in state["trace"] if l.startswith("reveal:"))


@pytest.mark.parametrize("seed", range(5))
def test_outcome_reveal_always_includes_the_last_two_episodes(monkeypatch, seed):
    """Live Waystar check: S4E10 (the answer) wasn't in the top-5 future scores.
    The last 2 episodes are always added, whatever the query vector."""
    paused, _ = _ask_and_pause(monkeypatch)
    vec = np.random.default_rng(seed).normal(size=DIM).astype(np.float32)
    monkeypatch.setattr(nodes, "embed_query", lambda text: vec)
    calls = _spy_g1(monkeypatch)
    state = graph.resume(UID, paused["thread_id"], reveal=True)
    assert store.last_ep_index(SLUG) == 41
    eps = [c["ep_index"] for c in state["chunks"]]
    assert {40, 41} <= set(eps)  # S4E10 + S5E1: spans the season break
    assert eps == sorted(eps) and len(eps) == len(set(eps))
    assert all(c["after"] >= BOUNDARY for c in calls)  # still never below progress
    line = next(l for l in state["trace"] if l.startswith("reveal:"))
    assert set(line.split("last 2 [")[1].rstrip("]").split(",")) == {"S4E10", "S5E1"}


def test_last_two_never_go_below_progress(monkeypatch):
    # Progress at S4E10 (ep 40): "last 2" must not reach back to ep 39 or 40.
    user_store.set_progress(UID, SLUG, "S4E10")
    stub_llm(monkeypatch, outcome=True, grade="enough")
    stub_probe(monkeypatch, found=True)
    paused = run(SLUG, 40, "Who ends up running it?")
    assert paused["status"] == "needs_approval"
    state = graph.resume(UID, paused["thread_id"], reveal=True)
    assert [c["ep_index"] for c in state["chunks"]] == [41]


def test_outcome_reveal_not_leading_with_latest_is_only_a_warning():
    chunks = [{"label": "S3E1", "ep_index": 21, "title": "T", "source_url": ""},
              {"label": "S5E1", "ep_index": 41, "title": "T", "source_url": ""}]
    base = {"show": SLUG, "boundary": 15, "boundary_label": "S2E5", "chunks": chunks,
            "asks_about_outcome": True, "reveal_boundary": 41, "revisions": 0}
    late = nodes.verify(base | {"draft": "They split [S3E1]. In the end they marry [S5E1]."})
    assert late["verify_errors"] == []  # a warning, never a revision
    assert "verify: WARNING reveal does not lead with latest cited episode [S5E1]" in late["trace"]
    good = nodes.verify(base | {"draft": "They end up married [S5E1]. Earlier they split [S3E1]."})
    assert good["verify_errors"] == [] and good["revealed"] is True
    assert not any("WARNING reveal" in line for line in good["trace"])


def test_trailing_citation_list_is_dropped_when_cited_inline():
    out = _verify("They meet [S1E1]. Nothing changes by S2E5 [S2E5]. [S1E1], [S2E5]")
    assert out["verify_errors"] == []
    assert out["final"] == "They meet [S1E1]. Nothing changes by S2E5 [S2E5]."
    assert "verify: dropped trailing citation list" in out["trace"]


def test_trailing_citation_list_without_inline_cites_is_an_error():
    out = _verify("They meet and nothing changes.\n[S1E1], [S2E5]")
    assert any("lumped at the end" in e for e in out["verify_errors"])


def test_final_season_start_real_label_format(monkeypatch):
    show = {"episodes": [{"label": l, "ep_index": i} for i, l in
                         enumerate(["S9E23", "S9E24", "S10E1", "S10E2", "S10E18"], start=1)]}
    monkeypatch.setitem(store._CACHE, "fake2", show)
    assert store.final_season_start("fake2") == 3



@pytest.mark.parametrize("reveal", [True, False])
def test_failed_safe_part_still_offers_approval(monkeypatch, reveal):
    # Live Waystar run 1: the safe part had no citations 3 times -> strict decline,
    # and the reveal was never offered.
    stub_llm(monkeypatch, outcome=True, grade="partial", answer="No citations at all.")
    stub_probe(monkeypatch, found=True)
    paused = run(SLUG, BOUNDARY, "Who ends up running it?")
    assert paused["status"] == "needs_approval"
    assert paused["approval"]["safe_text"] is None
    assert "failed after" in paused["error"]
    state = graph.resume(UID, paused["thread_id"], reveal=reveal)
    if reveal:
        assert state["revealed"] is True and state["revealed_text"].startswith(REVEALED_TEXT)
        assert state["final"] == state["revealed_text"]  # no safe part to show first
    else:
        assert state["final"] == prompts.STRICT_DECLINE and not state.get("revealed")


def test_resume_retries_a_run_that_failed_after_approval(monkeypatch, fake_users):
    paused, _ = _ask_and_pause(monkeypatch)
    real_embed = nodes.embed_query

    def flaky(text):
        raise RuntimeError("NIM embed timeout")
    monkeypatch.setattr(nodes, "embed_query", flaky)
    with pytest.raises(RuntimeError):
        graph.resume(UID, paused["thread_id"], reveal=True)
    monkeypatch.setattr(nodes, "embed_query", real_embed)

    with pytest.raises(PermissionError):  # retry is still owner-only
        graph.resume("u_other", paused["thread_id"], reveal=True)
    with pytest.raises(ValueError, match="already approved"):
        graph.resume(UID, paused["thread_id"], reveal=False)
    state = graph.resume(UID, paused["thread_id"], reveal=True)  # retry
    assert state["status"] == "done" and state["revealed"] is True
    assert len(fake_users["reveals"]) == 1
    with pytest.raises(ValueError, match="not waiting"):  # finished: never re-run
        graph.resume(UID, paused["thread_id"], reveal=True)


def test_run_that_failed_before_approval_cannot_be_resumed(monkeypatch):
    stub_llm(monkeypatch, outcome=True)
    stub_probe(monkeypatch, found=True)
    monkeypatch.setattr(nodes, "g2_probe", lambda *a: (_ for _ in ()).throw(RuntimeError("down")))
    monkeypatch.setattr(graph, "uuid4", lambda: "fixed")
    with pytest.raises(RuntimeError):
        run(SLUG, BOUNDARY, "Who ends up running it?")
    with pytest.raises(ValueError, match="not waiting"):
        graph.resume(UID, f"{UID}:fixed", reveal=True)
