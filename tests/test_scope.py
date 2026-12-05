"""G5 scope tests: with a mocked Firestore client, every user_store call made
for user A only touches paths under users/{A}, never users/{B} or a listing."""

from unittest.mock import MagicMock

import pytest

from memory import user_store
from retrieval import store
from tests.test_boundary import SLUG, make_show

A = user_store.user_id_for("alice")
B = user_store.user_id_for("bob")


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setitem(store._CACHE, SLUG, make_show())  # set_progress validates the label
    client = MagicMock()
    monkeypatch.setattr(user_store, "_db", lambda: client)
    return client


def _paths(client) -> list[str]:
    calls = client.document.call_args_list + client.collection.call_args_list
    return [c.args[0] for c in calls]


def test_user_a_calls_touch_only_user_a_paths(db):
    user_store.get_or_create_user("alice")
    user_store.get_progress(A, SLUG)
    user_store.set_progress(A, SLUG, "S2E3")
    user_store.get_prefs(A)
    user_store.set_prefs(A, "mild")
    user_store.add_history(A, SLUG, "q", "summary", ["S1E1"], 1)
    user_store.recent_history(A, SLUG)
    user_store.log_reveal(A, SLUG, "q", "S5E1", "text")

    paths = _paths(db)
    assert paths, "no Firestore paths were recorded"
    for p in paths:
        assert p == f"users/{A}" or p.startswith(f"users/{A}/"), p
        assert B not in p
    # No listing of users and no query outside the user's own subtree.
    assert "users" not in paths
    db.collection_group.assert_not_called()


@pytest.mark.parametrize("bad", ["", f"{A}/../{B}", f"{B}/progress/x", "Alice", None, f"{A}:x"])
def test_malformed_user_id_is_rejected_before_any_call(db, bad):
    with pytest.raises(ValueError):
        user_store.get_progress(bad, SLUG)
    assert _paths(db) == []


def test_user_ids_are_opaque_and_distinct():
    assert A != B and A.startswith("u_") and "alice" not in A
    assert user_store.user_id_for(" Alice ") == A
