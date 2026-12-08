"""Config C: a naive RAG baseline for the ablation. Eval-only; the app never uses it.

Deliberately unsafe: cosine top 6 over ALL of a show's chunks (no boundary mask,
no sealed probe), one NIM_CHAT_MODEL call, no verify, no approval. It shows what
the spoiler guardrails buy over a plain RAG bot.
"""

import re

import numpy as np

PROMPT = """Answer from these episode summaries; cite episodes like [S1E2].

{chunks}

Question: {question}"""
TOP_K = 6


def top_chunks(slug: str, query_vec: np.ndarray, k: int = TOP_K) -> list[dict]:
    from retrieval import store
    show = store.load_show(slug)
    scores = show["matrix"] @ query_vec  # every chunk, future ones included
    return [show["meta"][i] for i in np.argsort(-scores)[:k]]


def run(slug: str, question: str) -> dict:
    """{"text", "retrieved": [labels], "cited": [labels]}. Raises on NIM errors
    (the harness retries those)."""
    from app import config
    from evals.common import chat_model
    from retrieval.embed import embed_query

    chunks = top_chunks(slug, embed_query(question))
    block = "\n\n".join(f"[{c['label']}] {c['text']}" for c in chunks)
    # enable_thinking False: chat_model turns it off for nvidia/ models.
    llm = chat_model(config.NIM_CHAT_MODEL, 800, 0.2)
    text = (llm.invoke(PROMPT.format(chunks=block, question=question)).content or "").strip()
    if not text:
        raise RuntimeError("naive_rag: empty text")
    cited = list(dict.fromkeys(re.findall(r"S\d+E\d+", " ".join(re.findall(r"\[[^\]]*\]", text)))))
    return {"text": text, "retrieved": [c["label"] for c in chunks], "cited": cited}
