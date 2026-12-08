"""FastAPI entry point: the JSON API over the agent graph and the user store,
plus the one-page frontend (app/static/) served at "/".

All agent work goes through agent.graph.run / resume; progress and prefs go
through memory.user_store. Routes are plain `def`, so FastAPI runs the blocking
graph calls in its threadpool.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from agent import graph
from agent.nodes import MARKER_RE
from app import config
from app.trace import sanitize_trace
from guardrails import rate_limit
from memory import user_store
from retrieval import store

log = logging.getLogger("spoiler_shield")

MAX_QUESTION = 500  # GUARDRAIL (G7): input length cap
UserId = Annotated[str, Field(pattern=user_store._USER_ID_RE.pattern)]
STATIC = Path(__file__).parent / "static"
# GUARDRAIL: answers come from an LLM and Wikipedia. Even if text were ever put in
# the DOM as HTML, this CSP blocks inline scripts and any script/connection not
# from this origin. app.js renders server text with textContent only.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
       "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
       "frame-ancestors 'none'")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load all 3 shows' chunk caches and entities once per instance. If Firestore
    is unreachable the instance fails to start instead of failing every request."""
    for slug in config.SHOWS:
        store.load_show(slug)
        store.load_entities(slug)
    from memory.checkpointer import get_checkpointer
    get_checkpointer()
    yield


app = FastAPI(title="Spoiler Shield", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(Exception)
def internal_error(_request: Request, exc: Exception) -> JSONResponse:
    """No stack traces or exception text in responses: log it, return a fixed body."""
    log.exception("unhandled error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "internal error"})


def _check_show(show: str) -> str:
    if show not in config.SHOWS:
        raise ValueError(f"unknown show {show!r}; one of {sorted(config.SHOWS)}")
    return show


class _ShowBody(BaseModel):
    show: str

    @field_validator("show")
    @classmethod
    def known_show(cls, v: str) -> str:
        return _check_show(v)


class UserBody(BaseModel):
    display_name: str = Field(min_length=1, max_length=64)

    @field_validator("display_name")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("display_name is empty")
        return v


class ProgressBody(_ShowBody):
    user_id: UserId
    label: str = Field(pattern=r"^S\d+E\d+$")


class PrefsBody(BaseModel):
    user_id: UserId
    spoiler_tolerance: Literal["strict", "mild"]


class ChatBody(_ShowBody):
    user_id: UserId
    question: str = Field(min_length=1, max_length=MAX_QUESTION)


class ApproveBody(BaseModel):
    user_id: UserId
    thread_id: str = Field(min_length=1, max_length=128)
    reveal: bool


def _query_args(user_id: str, show: str | None = None) -> None:
    """Same checks as the body models, for GET query parameters."""
    if not user_store._USER_ID_RE.match(user_id):
        raise HTTPException(422, "invalid user_id")
    if show is not None and show not in config.SHOWS:
        raise HTTPException(422, f"unknown show {show!r}; one of {sorted(config.SHOWS)}")


def _agent_call(fn, *args) -> dict:
    """Run the agent and map its expected refusals to HTTP errors."""
    from langchain_core.tracers.langchain import wait_for_all_tracers
    try:
        return fn(*args)
    except PermissionError as e:  # GUARDRAIL (G6): thread belongs to another user
        raise HTTPException(403, str(e))
    except ValueError as e:
        msg = str(e)
        if msg.startswith("no progress set for "):
            show = msg.removeprefix("no progress set for ").split(":")[0]
            raise HTTPException(400, f"no progress set for {show}: POST /api/progress first")
        if "not waiting for approval" in msg or "already approved" in msg:
            raise HTTPException(409, msg)
        if msg == "question is empty after removing tags":
            raise HTTPException(422, msg)
        raise  # anything else is a bug: 500 without details
    finally:
        # Cloud Run throttles CPU once the response is sent: flush LangSmith first.
        wait_for_all_tracers()


def _to_response(state: dict) -> dict:
    """The one response shape for /chat and /approve. The trace is sanitized
    (app/trace.py); the full trace is in LangSmith only."""
    tolerance = state.get("tolerance", "strict")
    trace = sanitize_trace(state.get("trace"), tolerance)
    if state["status"] == "needs_approval":
        a = state["approval"]
        out = {"status": "needs_approval", "thread_id": state["thread_id"],
               "card_text": a["card"], "safe_text": a.get("safe_text"), "trace": trace,
               "run_id": state.get("run_id")}
        # GUARDRAIL: strict mode never learns WHERE the topic starts (episode).
        if tolerance == "mild":
            out["episode"] = a["episode"]
        return out
    if state.get("revealed"):
        # Safe part and revealed part apart, so the UI can blur only revealed_text.
        safe = state.get("safe_answer")
        answer, revealed_text = (safe["text"] if safe else ""), state.get("revealed_text")
    else:
        answer, revealed_text = state.get("final", ""), None
    # GUARDRAIL: a citation past the viewer's progress is flagged `revealed`, so the
    # UI puts its chip (titles alone can spoil) inside the blurred block.
    revealed = bool(state.get("revealed"))
    citations = [{"label": c["label"], "title": c["title"], "url": c["source_url"],
                  "plot_url": c.get("plot_url") or None,
                  "revealed": revealed and store.label_to_index(state["show"], c["label"]) > state["boundary"]}
                 for c in state.get("citations") or []]
    return {"status": "answered", "answer": answer, "revealed_text": revealed_text,
            "citations": citations, "trace": trace, "run_id": state.get("run_id")}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """The single page. CSP and nosniff are set here, on the HTML document."""
    return FileResponse(STATIC / "index.html", headers={
        "Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-cache"})


@app.get("/healthz")
def healthz() -> dict:
    """Liveness check for local runs and Cloud Run."""
    return {"ok": True}


@app.post("/api/users")
def create_user(body: UserBody) -> dict:
    return {"user_id": user_store.get_or_create_user(body.display_name)}


@app.get("/api/shows")
def shows() -> list[dict]:
    out = []
    for slug, meta in config.SHOWS.items():
        eps = sorted(store.load_show(slug)["episodes"], key=lambda e: e["ep_index"])
        out.append({"slug": slug, "name": meta["name"], "episode_count": len(eps),
                    "labels": [e["label"] for e in eps]})
    return out


@app.get("/api/progress")
def get_progress(user_id: str, show: str) -> dict:
    _query_args(user_id, show)
    p = user_store.get_progress(user_id, show) or {}
    return {"show": show, "label": p.get("label"), "ep_index": p.get("ep_index")}


@app.post("/api/progress")
def set_progress(body: ProgressBody) -> dict:
    # GUARDRAIL (G5): the ONLY way progress changes; the agent has no tool for it.
    try:
        store.label_to_index(body.show, body.label)
    except ValueError as e:
        raise HTTPException(422, str(e))
    p = user_store.set_progress(body.user_id, body.show, body.label)
    return {"show": body.show, "label": p["label"], "ep_index": p["ep_index"]}


@app.get("/api/prefs")
def get_prefs(user_id: str) -> dict:
    _query_args(user_id)
    return {"spoiler_tolerance": user_store.get_prefs(user_id)["spoiler_tolerance"]}


@app.post("/api/prefs")
def set_prefs(body: PrefsBody) -> dict:
    user_store.set_prefs(body.user_id, body.spoiler_tolerance)
    return {"spoiler_tolerance": body.spoiler_tolerance}


@app.get("/api/history")
def history(user_id: str, show: str) -> list[dict]:
    """Last 5 turns for this show, oldest first: {question, summary}. Revealed
    turns are stored as markers only (agent/nodes.py save_memory)."""
    _query_args(user_id, show)
    p = user_store.get_progress(user_id, show)
    if not p:
        return []
    # GUARDRAIL: strict mode never sees where a reveal started. Markers saved in
    # mild mode (or before Run 7) lose their episode while the user is strict.
    strict = user_store.get_prefs(user_id)["spoiler_tolerance"] != "mild"
    # GUARDRAIL: same rule as load_context. If the user moved progress back, a
    # summary that drew on episodes past the CURRENT boundary is not shown.
    return [{"question": t["question"],
             "summary": "revealed" if strict and MARKER_RE.fullmatch(t["answer_summary"])
             else t["answer_summary"]}
            for t in user_store.recent_history(user_id, show)
            if t.get("max_ep", 0) <= p["ep_index"]]


def _rate_limit(user_id: str) -> None:
    """GUARDRAIL (G7): 20 requests/min per user_id across /chat and /approve,
    checked before any agent (LLM) work."""
    try:
        rate_limit.check(user_id)
    except rate_limit.RateLimited as e:
        raise HTTPException(429, str(e), headers={"Retry-After": str(e.retry_after)})


@app.post("/api/chat")
def chat(body: ChatBody) -> dict:
    _rate_limit(body.user_id)
    return _to_response(_agent_call(graph.run, body.user_id, body.show, body.question))


@app.post("/api/approve")
def approve(body: ApproveBody) -> dict:
    # GUARDRAIL (G6): the only route past the approval interrupt. graph.resume
    # rejects (403) a thread_id that doesn't start with f"{user_id}:".
    _rate_limit(body.user_id)
    return _to_response(_agent_call(graph.resume, body.user_id, body.thread_id, body.reveal))
