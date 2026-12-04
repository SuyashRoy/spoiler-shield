"""Guardrail G1: boundary-safe retrieval. Rows past the user's boundary are
removed BEFORE any score is computed, so future episodes cannot be ranked,
returned or passed to the LLM from here."""

import numpy as np

from retrieval import store


def retrieve_safe(slug: str, query_vec: np.ndarray, boundary: int, k: int = 6) -> list[dict]:
    """Top-k chunks with ep_index <= boundary, each a metadata dict plus "score"."""
    if boundary <= 0:
        return []
    show = store.load_show(slug)

    # G1: mask first, then slice. Only rows at or before the boundary are kept...
    rows = np.flatnonzero(show["ep_idx"] <= boundary)
    if rows.size == 0:
        return []
    # ...and only those rows are scored. Future rows never reach this multiply.
    scores = show["matrix"][rows] @ query_vec

    top = np.argsort(-scores)[:k]
    return [show["meta"][rows[i]] | {"score": float(scores[i])} for i in top]
