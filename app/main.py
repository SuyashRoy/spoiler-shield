"""FastAPI entry point. Run 1 exposes only the health check."""

from fastapi import FastAPI

app = FastAPI(title="Spoiler Shield")


@app.get("/healthz")
def healthz() -> dict:
    """Liveness check for local runs and Cloud Run."""
    return {"ok": True}
