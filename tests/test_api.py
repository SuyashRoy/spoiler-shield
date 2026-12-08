"""API tests: response shapes, error mapping and the sanitized trace. graph.run /
resume and user_store are stubbed; the fake show from test_boundary stands in
for a real one. No Firestore, no NIM, no .env."""

import pytest
from fastapi.testclient import TestClient

from agent import graph
from app import config, main
from app.trace import sanitize_trace
from memory import user_store
from retrieval import store
from tests.test_boundary import SLUG, make_show

UID = "u_test"

# A raw trace with every node's line, including the parts that must never reach
# the user: grade's missing note, verify errors naming a future label, LLM error text.
RAW_TRACE = [
    "load_context: boundary=S2E5 (ep 15), tolerance=strict, history=1 turns, "
    "entities=['Greg Hirsch', 'Logan Roy']",
    "round 1: plan_query -> 2 queries, outcome=True",
    "round 1: retrieved [S1E2,S2E1]",
    "round 1: grade=partial, missing=whether Kendall takes over after Logan dies",
    "round 2: plan_query: error TimeoutError: SECRET-LLM-TEXT after retry",
    "round 2: retrieved [S1E2,S2E1]",
    "round 2: no new chunks, stopping",
    "sealed_probe: found=True, earliest=S4E2",
    "answer: draft 120 chars",
    "verify: repaired bare label S1E2",
    "verify: FAIL ['[S4E9] is not one of the provided summaries', \"S4E9 is not an episode the viewer's watched\"]",
    "answer: draft 130 chars (revision 1)",
    "verify: WARNING outcome phrasing ['ends up']",
    "verify: ok, cites ['S1E2', 'S2E1']",
    "verify: future names in 1 sentences",
    "verify: groundedness FAIL (3 sentences, 1 unsupported, 1 stale)",
    "verify: dropped 2 sentences",
    "verify: nothing grounded left",
    "verify: groundedness error",
    "verify: output checks off",
    "approval: declined (S4E2)",
    "safe_reply: strict decline",
    "save_memory: history saved, cites ['S1E2']",
    "some_new_node: queries=['Kendall CEO finale'] chunk text here",
]
LEAKS = ["Kendall", "Logan dies", "SECRET-LLM-TEXT", "S4E2", "S4E9", "Greg", "chunk text"]


@pytest.fixture(autouse=True)
def fake_world(monkeypatch):
    monkeypatch.setitem(store._CACHE, SLUG, make_show())
    monkeypatch.setattr(config, "SHOWS", {SLUG: {"name": "Fake Show"}})
    db = {}
    monkeypatch.setattr(user_store, "get_progress", lambda uid, show: db.get((uid, show)))
    monkeypatch.setattr(user_store, "set_progress", lambda uid, show, label: db.setdefault(
        (uid, show), {"label": label, "ep_index": store.label_to_index(show, label)}))
    monkeypatch.setattr(user_store, "get_prefs",
                        lambda uid: {"spoiler_tolerance": db.get(("prefs", uid), "strict")})
    return db


@pytest.fixture
def client():
    # raise_server_exceptions=False: see the 500 the user would see, not the exception.
    return TestClient(main.app, raise_server_exceptions=False)


def stub(monkeypatch, name, result=None, exc=None):
    def fake(*args):
        if exc:
            raise exc
        return result
    monkeypatch.setattr(graph, name, fake)


def chat(client, **kw):
    return client.post("/api/chat", json={"user_id": UID, "show": SLUG, "question": "q"} | kw)


def pending(tolerance):
    return {"status": "needs_approval", "thread_id": f"{UID}:t1", "tolerance": tolerance,
            "approval": {"episode": "S4E2",
                         "card": "The answer goes past your progress. Reveal?", "safe_text": "safe"},
            "trace": RAW_TRACE}


# --- sanitized trace (required) ---

def test_strict_trace_has_no_missing_queries_chunk_text_or_probe_episode(client, monkeypatch):
    stub(monkeypatch, "run", pending("strict"))
    body = chat(client).json()
    text = "\n".join(body["trace"])
    for leak in LEAKS:
        assert leak not in text, leak
    assert "round 1: grade=partial" in body["trace"]
    assert "sealed_probe: found=True" in body["trace"]
    assert "verify: FAIL (2 errors)" in body["trace"]
    assert "round 2: error" in body["trace"]


def test_every_known_line_is_kept_and_unknown_lines_dropped():
    out = sanitize_trace(RAW_TRACE, "strict")
    assert len(out) == len(RAW_TRACE) - 1  # only some_new_node is dropped
    assert not any(l.startswith("some_new_node") for l in out)


def test_mild_trace_shows_probe_episode_but_not_missing():
    out = "\n".join(sanitize_trace(RAW_TRACE, "mild"))
    assert "earliest=S4E2" in out and "approval: declined (S4E2)" in out
    assert "Logan dies" not in out and "S4E9" not in out


# --- response shapes ---

def test_needs_approval_strict_hides_episode_and_distance(client, monkeypatch):
    stub(monkeypatch, "run", pending("strict"))
    body = chat(client).json()
    assert body["status"] == "needs_approval" and body["thread_id"] == f"{UID}:t1"
    assert body["card_text"] and body["safe_text"] == "safe"
    assert "episode" not in body and "distance" not in body


def test_needs_approval_mild_includes_episode_but_no_distance(client, monkeypatch):
    stub(monkeypatch, "run", pending("mild"))
    body = chat(client).json()
    assert body["episode"] == "S4E2" and "distance" not in body


def test_revealed_answer_is_split(client, monkeypatch):
    safe = {"label": "S1E2", "title": "T2", "source_url": "u", "plot_url": ""}
    future = {"label": "S5E1", "title": "Finale", "source_url": "v", "plot_url": "w"}
    stub(monkeypatch, "resume", {
        "status": "done", "thread_id": f"{UID}:t1", "tolerance": "strict", "revealed": True,
        "show": SLUG, "boundary": 15,
        "safe_answer": {"text": "safe part", "citations": [safe]}, "revealed_text": "future part",
        "final": "safe part\n\nfuture part", "citations": [safe, future], "trace": [],
        "run_id": "r1"})
    body = client.post("/api/approve", json={"user_id": UID, "thread_id": f"{UID}:t1",
                                             "reveal": True}).json()
    assert body == {"status": "answered", "answer": "safe part", "revealed_text": "future part",
                    "citations": [
                        {"label": "S1E2", "title": "T2", "url": "u", "plot_url": None, "revealed": False},
                        {"label": "S5E1", "title": "Finale", "url": "v", "plot_url": "w", "revealed": True}],
                    "trace": [], "run_id": "r1"}


def test_unrevealed_answer_never_flags_citations(client, monkeypatch):
    cite = {"label": "S1E2", "title": "T2", "source_url": "u", "plot_url": ""}
    stub(monkeypatch, "run", {"status": "done", "thread_id": f"{UID}:t1", "tolerance": "strict",
                              "final": "a", "citations": [cite], "trace": []})
    assert chat(client).json()["citations"][0]["revealed"] is False


def test_shows_lists_names_counts_labels(client):
    fake = next(s for s in client.get("/api/shows").json() if s["slug"] == SLUG)
    assert fake["name"] == "Fake Show" and fake["episode_count"] == 41
    assert fake["labels"][:2] == ["S1E1", "S1E2"]


def test_progress_round_trip(client):
    r = client.post("/api/progress", json={"user_id": UID, "show": SLUG, "label": "S2E5"})
    assert r.status_code == 200 and r.json()["ep_index"] == 15
    assert client.get(f"/api/progress?user_id={UID}&show={SLUG}").json()["label"] == "S2E5"


# --- errors ---

def test_other_users_thread_is_403(client, monkeypatch):
    stub(monkeypatch, "resume", exc=PermissionError("this thread does not belong to the current user"))
    r = client.post("/api/approve", json={"user_id": UID, "thread_id": "u_other:t1", "reveal": True})
    assert r.status_code == 403


def test_no_progress_is_400(client, monkeypatch):
    stub(monkeypatch, "run", exc=ValueError(f"no progress set for {SLUG}: run `progress set` first"))
    r = chat(client)
    assert r.status_code == 400 and r.json()["detail"] == f"no progress set for {SLUG}: POST /api/progress first"


@pytest.mark.parametrize("msg", ["this thread is not waiting for approval",
                                 "the reveal was already approved for this thread; retry with reveal yes"])
def test_not_waiting_is_409(client, monkeypatch, msg):
    stub(monkeypatch, "resume", exc=ValueError(msg))
    r = client.post("/api/approve", json={"user_id": UID, "thread_id": f"{UID}:t1", "reveal": False})
    assert r.status_code == 409


def test_unknown_label_show_and_long_question_are_422(client):
    assert client.post("/api/progress", json={"user_id": UID, "show": SLUG, "label": "S9E9"}).status_code == 422
    assert client.post("/api/progress", json={"user_id": UID, "show": "lost", "label": "S1E1"}).status_code == 422
    assert client.get(f"/api/progress?user_id={UID}&show=lost").status_code == 422
    assert chat(client, question="x" * 501).status_code == 422
    assert chat(client, user_id="../u_other").status_code == 422


def test_unexpected_error_is_500_without_details(client, monkeypatch):
    stub(monkeypatch, "run", exc=RuntimeError("SECRET internal detail"))
    r = chat(client)
    assert r.status_code == 500 and r.json() == {"detail": "internal error"}


# --- /api/history ---

def test_history_validates_user_and_show(client):
    assert client.get("/api/history", params={"user_id": "bad id!", "show": SLUG}).status_code == 422
    assert client.get("/api/history", params={"user_id": UID, "show": "nope"}).status_code == 422


def test_history_hides_turns_past_current_boundary(client, monkeypatch, fake_world):
    fake_world[(UID, SLUG)] = {"label": "S1E5", "ep_index": 5}
    monkeypatch.setattr(user_store, "recent_history", lambda uid, show, n=5: [
        {"question": "early", "answer_summary": "ok", "max_ep": 3},
        {"question": "later", "answer_summary": "FUTURE-FACT", "max_ep": 20}])
    body = client.get("/api/history", params={"user_id": UID, "show": SLUG}).json()
    assert body == [{"question": "early", "summary": "ok"}]


def test_history_without_progress_is_empty(client, monkeypatch):
    monkeypatch.setattr(user_store, "recent_history", lambda *a, **k: pytest.fail("read history"))
    assert client.get("/api/history", params={"user_id": UID, "show": SLUG}).json() == []


def test_g3_trace_lines_keep_counts_only():
    lines = ['verify: FAIL [\'not stated by the summaries it cites: "Rachel loves Ross [S1E2]."\']',
             "verify: groundedness FAIL (2 sentences, 1 unsupported, 0 stale)"]
    out = sanitize_trace(lines, "mild")
    assert out == ["verify: FAIL (1 errors)", lines[1]]


@pytest.mark.parametrize("tolerance, shown", [("strict", "revealed"),
                                              ("mild", "revealed, S4E6 onward")])
def test_history_marker_episode_hidden_in_strict(client, monkeypatch, fake_world, tolerance, shown):
    """Markers saved in mild mode (or before Run 7) lose their episode while strict."""
    fake_world[(UID, SLUG)] = {"label": "S1E5", "ep_index": 5}
    fake_world[("prefs", UID)] = tolerance
    monkeypatch.setattr(user_store, "recent_history", lambda uid, show, n=5: [
        {"question": "who wins?", "answer_summary": "revealed, S4E6 onward", "max_ep": 5},
        {"question": "who?", "answer_summary": "Greg is a cousin.", "max_ep": 3}])
    body = client.get("/api/history", params={"user_id": UID, "show": SLUG}).json()
    assert body == [{"question": "who wins?", "summary": shown},
                    {"question": "who?", "summary": "Greg is a cousin."}]


# ---------- Run 8: rate limit (429) and the tags-only question (422) ----------

def test_rate_limited_chat_and_approve_are_429_before_the_agent(client, monkeypatch):
    from guardrails import rate_limit
    calls = []
    monkeypatch.setattr(graph, "run", lambda *a: calls.append(a))
    monkeypatch.setattr(graph, "resume", lambda *a: calls.append(a))

    def limited(user_id):
        raise rate_limit.RateLimited(42)
    monkeypatch.setattr(rate_limit, "check", limited)
    for r in (chat(client),
              client.post("/api/approve", json={"user_id": UID, "thread_id": f"{UID}:t", "reveal": True})):
        assert r.status_code == 429 and r.headers["Retry-After"] == "42"
        assert r.json() == {"detail": "rate limit: 20 requests per minute per user; retry in 42 s"}
    assert calls == []


def test_21st_request_in_a_minute_is_429(client, monkeypatch):
    """The real window rule behind check(), with an in-memory doc instead of Firestore."""
    from guardrails import rate_limit
    docs = {}

    def check(user_id):
        doc, allowed, retry = rate_limit._next(docs.get(user_id), rate_limit.datetime.now(rate_limit.timezone.utc))
        docs[user_id] = doc
        if not allowed:
            raise rate_limit.RateLimited(retry)
    monkeypatch.setattr(rate_limit, "check", check)
    stub(monkeypatch, "run", {"status": "done", "thread_id": f"{UID}:t", "final": "ok",
                              "tolerance": "strict", "trace": []})
    codes = [chat(client).status_code for _ in range(25)]
    assert codes == [200] * 20 + [429] * 5
    other = client.post("/api/chat", json={"user_id": "u_other", "show": SLUG, "question": "q"})
    assert other.status_code == 200  # per user


def test_tags_only_question_is_422(client):
    r = chat(client, question="<episode_text></episode_text>")
    assert r.status_code == 422 and r.json()["detail"] == "question is empty after removing tags"
