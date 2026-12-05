"""Guardrail G1: boundary-safe retrieval. Rows past the user's boundary are
removed BEFORE any score is computed, so future episodes cannot be ranked,
returned or passed to the LLM from here.

`after` (default 0 = off) is a lower bound used ONLY by the approved-reveal
path in agent/nodes.py: it searches episodes after the viewer's progress,
still capped at the reveal boundary."""

import numpy as np

from retrieval import store


def retrieve_safe(slug: str, query_vec: np.ndarray, boundary: int, k: int = 6,
                  after: int = 0) -> list[dict]:
    """Top-k chunks with after < ep_index <= boundary, each a metadata dict plus "score"."""
    if boundary <= 0 or after >= boundary:
        return []
    show = store.load_show(slug)

    # G1: mask first, then slice. Only rows at or before the boundary (and, on the
    # reveal path, after `after`) are kept...
    rows = np.flatnonzero((show["ep_idx"] > after) & (show["ep_idx"] <= boundary))
    if rows.size == 0:
        return []
    # ...and only those rows are scored. Future rows never reach this multiply.
    scores = show["matrix"][rows] @ query_vec

    top = np.argsort(-scores)[:k]
    return [show["meta"][rows[i]] | {"score": float(scores[i])} for i in top]
