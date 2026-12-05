"""Durable LangGraph checkpointer: FirestoreSaver, so a paused approval survives a
process exit or a Cloud Run instance swap. Checkpoints live in the top-level
`checkpoints` collection keyed by thread_id ("{user_id}:{uuid}"); ownership is
enforced by the thread_id prefix check in agent/graph.py (G6).
"""

from functools import lru_cache

from langgraph_checkpoint_firestore import FirestoreSaver

from app import config
from memory.db import get_db


@lru_cache(maxsize=1)
def get_checkpointer() -> FirestoreSaver:
    saver = FirestoreSaver(config.GCP_PROJECT, "checkpoints")
    # FirestoreSaver builds its own client on the (default) database and ignores
    # FIRESTORE_DATABASE; point it at the app's shared client instead.
    saver.client = get_db()
    saver.checkpoints_collection = saver.client.collection("checkpoints")
    return saver
