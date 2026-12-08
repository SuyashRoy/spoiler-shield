"""G7 rate limit: 20 requests per minute per user_id, shared by /api/chat and
/api/approve. A fixed-window counter in Firestore at rate_limits/{user_id},
updated in a transaction so concurrent requests (and Cloud Run instances)
can't both take the last slot. Fixed window: a burst across a window edge can
reach 2x the limit in a short time, which is fine for this app.
"""

from datetime import datetime, timezone

from memory.user_store import _USER_ID_RE

LIMIT = 20
WINDOW_S = 60


class RateLimited(Exception):
    def __init__(self, retry_after: int):
        super().__init__(f"rate limit: {LIMIT} requests per minute per user; "
                         f"retry in {retry_after} s")
        self.retry_after = retry_after


def _next(doc: dict | None, now: datetime) -> tuple[dict, bool, int]:
    """(new doc, allowed, retry_after seconds). Pure: tested without Firestore."""
    if not doc or (now - doc["window_start"]).total_seconds() >= WINDOW_S:
        return {"window_start": now, "count": 1}, True, 0
    if doc["count"] >= LIMIT:
        left = WINDOW_S - (now - doc["window_start"]).total_seconds()
        return doc, False, max(1, int(left + 0.999))
    return {"window_start": doc["window_start"], "count": doc["count"] + 1}, True, 0


def check(user_id: str) -> None:
    """Count one request for user_id; raise RateLimited if over the limit."""
    from google.cloud import firestore

    from memory.db import get_db

    # GUARDRAIL (G5): the path is built only from a validated user_id (no "/").
    if not isinstance(user_id, str) or not _USER_ID_RE.match(user_id):
        raise ValueError(f"invalid user_id {user_id!r}")
    db = get_db()
    ref = db.collection("rate_limits").document(user_id)

    @firestore.transactional
    def step(tx) -> int:
        snap = ref.get(transaction=tx)
        doc, allowed, retry = _next(snap.to_dict() if snap.exists else None,
                                    datetime.now(timezone.utc))
        if allowed:
            tx.set(ref, doc)
        return retry

    retry = step(db.transaction())
    if retry:
        raise RateLimited(retry)
