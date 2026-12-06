"""In-process cache of one show's chunks (embedding matrix + metadata) and its
episode list, loaded from Firestore. Firestore stays the source of truth.

app.config and memory.db are imported inside load_show, so tests can fill
_CACHE with a fake show and never need .env, credentials or the network.
"""

import numpy as np

# slug -> {"matrix": float32 (n, d), rows L2-normalised,
#          "ep_idx": int array (n,), ep_index of each row,
#          "meta":   list of n dicts (chunk_id, ep_index, label, title, text, source_url, sources),
#          "episodes": full episode list [{label, ep_index, title}], incl. chunkless ones}
_CACHE: dict[str, dict] = {}


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise each row so a dot product is a cosine score."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def load_show(slug: str) -> dict:
    """Return the cached show, reading it from Firestore on first use."""
    if slug in _CACHE:
        return _CACHE[slug]

    from google.cloud.firestore_v1.base_query import FieldFilter

    from app import config
    from memory.db import get_db

    db = get_db()
    show = db.collection("shows").document(slug).get()
    if not show.exists:
        raise ValueError(f"shows/{slug} not found: run `python -m ingest.ingest_show --show {slug}`")
    show = show.to_dict()

    # Vectors from different embedding models are not comparable: refuse to mix them.
    if show.get("embed_model") != config.NIM_EMBED_MODEL:
        raise RuntimeError(f"{slug} was embedded with {show.get('embed_model')!r} but "
                           f"NIM_EMBED_MODEL is {config.NIM_EMBED_MODEL!r}: re-run ingest")

    docs = db.collection("chunks").where(filter=FieldFilter("show_id", "==", slug)).stream()
    rows = sorted((d.to_dict() | {"chunk_id": d.id} for d in docs), key=lambda r: r["ep_index"])
    if not rows:
        raise ValueError(f"no chunks found for {slug}")
    bad = [r["label"] for r in rows if len(r["embedding"]) != show["embed_dims"]]
    if bad:
        raise RuntimeError(f"{slug}: embeddings not {show['embed_dims']}-dim for {bad[:5]}")

    _CACHE[slug] = {
        "matrix": normalise_rows(np.array([r["embedding"] for r in rows], dtype=np.float32)),
        "ep_idx": np.array([r["ep_index"] for r in rows], dtype=np.int64),
        "meta": [{k: r[k] for k in ("chunk_id", "ep_index", "label", "title", "text", "source_url")}
                 | {"sources": r.get("sources", [])} for r in rows],  # pre-5.2 chunks: no sources
        "episodes": show["episodes"],
    }
    return _CACHE[slug]


def label_to_index(slug: str, label: str) -> int:
    """"S2E3" -> its ep_index, from the full episode list (works for chunkless episodes)."""
    for ep in load_show(slug)["episodes"]:
        if ep["label"] == label:
            return ep["ep_index"]
    raise ValueError(f"{slug} has no episode {label!r}")


def index_to_label(slug: str, ep_index: int) -> str:
    """13 -> its label, e.g. "S2E3"."""
    for ep in load_show(slug)["episodes"]:
        if ep["ep_index"] == ep_index:
            return ep["label"]
    raise ValueError(f"{slug} has no episode with ep_index {ep_index}")


def last_index(slug: str) -> int:
    """ep_index of the show's final episode (the reveal boundary)."""
    return max(ep["ep_index"] for ep in load_show(slug)["episodes"])


def last_ep_index(slug: str) -> int:
    """ep_index of the show's last episode (from the full list, chunk or not)."""
    return max(e["ep_index"] for e in load_show(slug)["episodes"])


def final_season_start(slug: str) -> int:
    """ep_index of episode 1 of the show's final season."""
    eps = load_show(slug)["episodes"]
    season = max(eps, key=lambda e: e["ep_index"])["label"].split("E")[0]  # "S10E18" -> "S10"
    return min(e["ep_index"] for e in eps if e["label"].split("E")[0] == season)


# slug -> {full name: first ep_index seen}, from show_entities/{slug}.
_ENTITIES: dict[str, dict[str, int]] = {}


def load_entities(slug: str) -> dict[str, int]:
    """Cached {name: first ep_index} map. Callers MUST filter by the boundary
    before showing names to the LLM: late arrivals are future information."""
    if slug not in _ENTITIES:
        from memory.db import get_db

        doc = get_db().collection("show_entities").document(slug).get()
        _ENTITIES[slug] = (doc.to_dict() or {}).get("entities", {}) if doc.exists else {}
    return _ENTITIES[slug]
