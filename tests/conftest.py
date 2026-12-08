"""Dummy values for app.config's required env vars, so modules that import it
(app.main) load in tests without a .env. setdefault keeps any real value, and
load_dotenv never overrides a set var, so tests never reach NIM or LangSmith."""

import os

for _name in ("GCP_PROJECT", "GCP_REGION", "NVIDIA_API_KEY", "NIM_CHAT_MODEL",
              "NIM_EMBED_MODEL", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
    os.environ.setdefault(_name, "test")
os.environ.setdefault("LANGSMITH_TRACING", "false")


import pytest


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    """The real limiter needs Firestore. Rate-limit tests patch check() themselves."""
    from guardrails import rate_limit
    monkeypatch.setattr(rate_limit, "check", lambda user_id: None)
