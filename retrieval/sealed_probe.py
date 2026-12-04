"""Guardrail G2: sealed probe. Searches ONLY episodes past the boundary and
reports whether one matches and which is earliest. It never returns text,
titles or scores of future chunks."""

import numpy as np

from retrieval import store


def probe(slug: str, query_vec: np.ndarray, boundary: int, threshold: float | None = None) -> dict:
    """{"found": bool, "earliest_episode": "S4E10" | None, "ep_index": int | None}."""
    if threshold is None:
        from app import config  # read at call time so a changed .env takes effect
        threshold = config.PROBE_THRESHOLD
    show = store.load_show(slug)

    rows = np.flatnonzero(show["ep_idx"] > boundary)  # future rows only
    if rows.size:
        scores = show["matrix"][rows] @ query_vec
        hits = rows[scores >= threshold]
        if hits.size:
            ep_index = int(show["ep_idx"][hits].min())  # earliest, not best-scoring
            # G2: a fresh dict with only these three keys; nothing else leaves this function.
            return {"found": True,
                    "earliest_episode": store.index_to_label(slug, ep_index),
                    "ep_index": ep_index}
    return {"found": False, "earliest_episode": None, "ep_index": None}
