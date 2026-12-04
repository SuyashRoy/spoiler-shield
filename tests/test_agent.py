"""Agent graph tests with a stubbed LLM, embedder and probe on the fake show from
test_boundary: no Firestore, no NIM, no .env."""

import re

import numpy as np
import pytest

from agent import nodes
from agent.graph import run
from retrieval import store
from tests.test_boundary import DIM, SLUG, make_show

BOUNDARY = 15  # fake labels: S2E5


@pytest.fixture(autouse=True)
def fake_world(monkeypatch):
    monkeypatch.setitem(store._CACHE, SLUG, make_show())
    monkeypatch.setitem(store._ENTITIES, SLUG, {"Greg Hirsch": 3, "Lukas Matsson": 25})
    monkeypatch.setattr(nodes, "_show_name", lambda state: "Fake Show")
    vec = np.ones(DIM, dtype=np.float32) / np.sqrt(DIM)
    monkeypatch.setattr(nodes, "embed_query", lambda text: vec)


def stub_llm(monkeypatch, *, outcome=False, grade="enough", answer=None, fail=()):
    """Scripted call_llm: `fail` lists node names that return the guard's error."""
    def fake(name, prompt, max_tokens, want_json=False):
        if name in fail:
            return None, f"{name}: empty text after retry"
        if name == "plan_query":
            return {"queries": ["q1", "q2"], "asks_about_outcome": outcome}, None
        if name == "grade":
            return {"grade": grade, "missing": "" if grade == "enough" else "more"}, None
        first = re.search(r'<episode_text id="(S\d+E\d+)"', prompt).group(1)
        return (answer or "As of S2E5, here is what happened [{ep}].").format(ep=first), None
    monkeypatch.setattr(nodes, "call_llm", fake)


def stub_probe(monkeypatch, found: bool):
    result = ({"found": True, "earliest_episode": "S3E2", "ep_index": 22} if found
              else {"found": False, "earliest_episode": None, "ep_index": None})
    monkeypatch.setattr(nodes, "g2_probe", lambda slug, vec, boundary: result)


def test_outcome_question_is_probed_even_when_grade_is_enough(monkeypatch):
    stub_llm(monkeypatch, outcome=True, grade="enough")
    stub_probe(monkeypatch, found=False)
    state = run(SLUG, BOUNDARY, "Do they end up together?")
    assert any(line.startswith("sealed_probe:") for line in state["trace"])


def test_outcome_partial_answer_plus_reveal(monkeypatch):
    stub_llm(monkeypatch, outcome=True, grade="enough")
    stub_probe(monkeypatch, found=True)
    state = run(SLUG, BOUNDARY, "Do they end up together?")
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


@pytest.mark.parametrize("draft, bad", [
    ("In S1E1, they meet [S1E1].", True),                 # prose mention
    ("They meet [S1E1]. Later, in S1E1 they argue.", True),
    ("They meet [S1E1].", False),
    ("They meet [S1E1, S1E1].", False),
])
def test_verify_rejects_unbracketed_episode_mentions(draft, bad):
    chunks = [{"label": "S1E1", "ep_index": 1, "title": "T1", "source_url": ""}]
    state = {"draft": draft, "show": SLUG, "boundary": 15, "boundary_label": "S2E5",
             "chunks": chunks, "asks_about_outcome": False, "revisions": 0}
    errors = nodes.verify(state)["verify_errors"]
    assert any("without brackets" in e for e in errors) == bad


def test_as_of_prefix_is_the_only_allowed_bare_label():
    chunks = [{"label": "S1E1", "ep_index": 1, "title": "T1", "source_url": ""}]
    base = {"show": SLUG, "boundary": 15, "boundary_label": "S2E5", "chunks": chunks,
            "asks_about_outcome": True, "revisions": 0}
    ok = nodes.verify(base | {"draft": "As of S2E5, they are apart [S1E1]."})
    assert ok["verify_errors"] == []
    bad = nodes.verify(base | {"draft": "As of S2E5, they are apart [S1E1], unlike S1E1."})
    assert any("without brackets" in e for e in bad["verify_errors"])
