"""One shared Firestore client for the whole app, created on first use."""

from functools import lru_cache

from google.cloud import firestore

from app import config


@lru_cache(maxsize=1)
def get_db() -> firestore.Client:
    """Return the app-wide Firestore client (built lazily so imports need no credentials)."""
    if config.FIRESTORE_DATABASE:
        return firestore.Client(project=config.GCP_PROJECT, database=config.FIRESTORE_DATABASE)
    return firestore.Client(project=config.GCP_PROJECT)
