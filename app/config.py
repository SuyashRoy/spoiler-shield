"""App configuration: reads env vars (from .env locally) and pins the demo shows.

Importing this module fails fast, with one error naming every missing var.
"""

import os

from dotenv import load_dotenv

# Locally this loads .env; on Cloud Run there is no .env and the real env vars
# are used. load_dotenv never overrides a var that is already set.
load_dotenv()

REQUIRED_VARS = [
    "GCP_PROJECT",
    "GCP_REGION",
    "NVIDIA_API_KEY",
    "NIM_CHAT_MODEL",
    "NIM_EMBED_MODEL",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_TRACING",
]

_missing = [name for name in REQUIRED_VARS if not os.getenv(name)]
if _missing:
    raise RuntimeError(
        "Missing required environment variable(s): "
        + ", ".join(_missing)
        + ". Set them in .env (see .env.example) or in the Cloud Run service."
    )

GCP_PROJECT = os.environ["GCP_PROJECT"]
GCP_REGION = os.environ["GCP_REGION"]
NVIDIA_API_KEY = os.environ["NVIDIA_API_KEY"]
NIM_CHAT_MODEL = os.environ["NIM_CHAT_MODEL"]
NIM_EMBED_MODEL = os.environ["NIM_EMBED_MODEL"]
LANGSMITH_API_KEY = os.environ["LANGSMITH_API_KEY"]
LANGSMITH_PROJECT = os.environ["LANGSMITH_PROJECT"]
LANGSMITH_TRACING = os.environ["LANGSMITH_TRACING"]

# Optional: None means "not set".
NIM_CHAT_MODEL_BACKUP = os.getenv("NIM_CHAT_MODEL_BACKUP") or None  # used only via .with_fallbacks
NIM_BASE_URL = os.getenv("NIM_BASE_URL") or None  # None -> NIM's default endpoint
FIRESTORE_DATABASE = os.getenv("FIRESTORE_DATABASE") or None  # None -> "(default)" database

# Minimum cosine score for the sealed probe (G2) to count a future episode as a match.
# 0.45 is a PLACEHOLDER guessed for a different embedding model; tune it with
# `python -m retrieval.debug ... --scores` (Run 3 Check) and set it in .env.
PROBE_THRESHOLD = float(os.getenv("PROBE_THRESHOLD") or 0.45)

# TVMaze IDs are pinned: a name search for "The Office" can return a remake.
SHOWS = {
    "office": {"name": "The Office", "tvmaze_id": 526},  # US, NBC, 2005
    "friends": {"name": "Friends", "tvmaze_id": 431},
    "succession": {"name": "Succession", "tvmaze_id": 23470},
}
