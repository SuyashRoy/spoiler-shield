"""Embed a user question with the same NIM model that embedded the chunks."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _embedder():
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

    from app import config

    kwargs = {"model": config.NIM_EMBED_MODEL, "api_key": config.NVIDIA_API_KEY}
    if config.NIM_BASE_URL:
        kwargs["base_url"] = config.NIM_BASE_URL
    return NVIDIAEmbeddings(**kwargs)


def embed_query(text: str) -> np.ndarray:
    """Return an L2-normalised float32 query vector. embed_query sends
    input_type="query"; ingest used embed_documents ("passage"), as the model expects."""
    vec = np.array(_embedder().embed_query(text), dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec
