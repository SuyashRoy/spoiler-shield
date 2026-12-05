"""Per-user durable memory in Firestore: profile + prefs, progress, history, reveals.

Every function takes user_id first, and every path is built by _user_path, so
it always starts with users/{user_id}. No function lists users or reads
another user's documents (G5; tests/test_scope.py checks this).
"""

import hashlib
import re
from datetime import datetime, timezone

from google.cloud.firestore_v1.base_query import FieldFilter

from retrieval import store

TOLERANCES = ("strict", "mild")
_USER_ID_RE = re.compile(r"^[a-z0-9_-]{1,64}$")


def _user_path(user_id: str, *parts: str) -> str:
    # GUARDRAIL (G5): user_id can't contain "/", so it can't point into another user's tree.
    if not isinstance(user_id, str) or not _USER_ID_RE.match(user_id):
        raise ValueError(f"invalid user_id {user_id!r}")
    return "/".join(("users", user_id) + parts)


def _db():
    """Imported lazily so tests (no .env) can import this module and mock the client."""
    from memory.db import get_db
    return get_db()


def _now():
    return datetime.now(timezone.utc)


def user_id_for(display_name: str) -> str:
    """Deterministic, opaque id: keeps names out of thread IDs and traces."""
    name = display_name.strip().lower()
    if not name:
        raise ValueError("display_name is empty")
    return "u_" + hashlib.sha256(name.encode()).hexdigest()[:16]


def get_or_create_user(display_name: str) -> str:
    user_id = user_id_for(display_name)
    ref = _db().document(_user_path(user_id))
    if not ref.get().exists:
        ref.set({"display_name": display_name.strip(), "prefs": {"spoiler_tolerance": "strict"},
                 "created_at": _now()})
    return user_id


def get_progress(user_id: str, show: str) -> dict | None:
    """{season, episode, label, ep_index, updated_at}, or None if never set."""
    doc = _db().document(_user_path(user_id, "progress", show)).get()
    return doc.to_dict() if doc.exists else None


def set_progress(user_id: str, show: str, label: str) -> dict:
    """Only POST /api/progress and the CLI call this. The agent never does."""
    ep_index = store.label_to_index(show, label)  # raises on an unknown label
    season, episode = (int(x) for x in re.match(r"S(\d+)E(\d+)$", label).groups())
    data = {"season": season, "episode": episode, "label": label, "ep_index": ep_index,
            "updated_at": _now()}
    _db().document(_user_path(user_id, "progress", show)).set(data)
    return data


def get_prefs(user_id: str) -> dict:
    doc = _db().document(_user_path(user_id)).get()
    prefs = (doc.to_dict() or {}).get("prefs", {}) if doc.exists else {}
    if prefs.get("spoiler_tolerance") not in TOLERANCES:
        prefs["spoiler_tolerance"] = "strict"  # default when missing or bad
    return prefs


def set_prefs(user_id: str, spoiler_tolerance: str) -> None:
    if spoiler_tolerance not in TOLERANCES:
        raise ValueError(f"spoiler_tolerance must be one of {TOLERANCES}")
    _db().document(_user_path(user_id)).set(
        {"prefs": {"spoiler_tolerance": spoiler_tolerance}}, merge=True)


def add_history(user_id: str, show: str, question: str, answer_summary: str,
                cited_eps: list, max_ep: int) -> None:
    """max_ep = highest ep_index the summary draws on; load_context uses it to drop
    turns that are past the viewer's current boundary."""
    _db().collection(_user_path(user_id, "history")).add(
        {"show_id": show, "question": question, "answer_summary": answer_summary,
         "cited_eps": cited_eps, "max_ep": max_ep, "ts": _now()})


def recent_history(user_id: str, show: str, n: int = 5) -> list[dict]:
    """Last n turns for this show, oldest first. Equality filter + sort in Python
    avoids a composite index; per-user, per-show history is small."""
    docs = _db().collection(_user_path(user_id, "history")) \
        .where(filter=FieldFilter("show_id", "==", show)).stream()
    rows = sorted((d.to_dict() for d in docs), key=lambda r: r["ts"])
    return rows[-n:]


def log_reveal(user_id: str, show: str, question: str, revealed_up_to: str,
               answer_text: str) -> None:
    """The ONLY place a revealed answer's text is stored (history gets a marker)."""
    _db().collection(_user_path(user_id, "reveals")).add(
        {"show_id": show, "question": question, "revealed_up_to": revealed_up_to,
         "answer_text": answer_text, "ts": _now()})
