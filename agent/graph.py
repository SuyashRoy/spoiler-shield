"""Builds the LangGraph agent (v2: Firestore memory + approval interrupt with a
durable checkpointer) and the run() / resume() helpers."""

import logging
from functools import lru_cache
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agent import nodes
from agent.state import State
from guardrails import injection

log = logging.getLogger("spoiler_shield")

# Worst case is ~20 steps (3 rounds + probe + 3 answer/verify) before the pause and
# ~10 after it, close to LangGraph's default limit of 25, so allow 40 per invoke.
RECURSION_LIMIT = 40


@lru_cache(maxsize=4)
def build_graph(checkpointer=None):
    g = StateGraph(State)
    for name in ("load_context", "plan_query", "retrieve_safe", "grade", "sealed_probe",
                 "answer", "verify", "approval", "safe_reply", "save_memory"):
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "load_context")
    g.add_edge("load_context", "plan_query")
    g.add_conditional_edges("plan_query", nodes.route_after_plan, ["retrieve_safe", "safe_reply"])
    g.add_conditional_edges("retrieve_safe", nodes.route_after_retrieve,
                            ["grade", "sealed_probe", "answer"])
    g.add_conditional_edges("grade", nodes.route_after_grade,
                            ["answer", "plan_query", "sealed_probe", "safe_reply"])
    g.add_conditional_edges("sealed_probe", nodes.route_after_probe,
                            ["answer", "approval", "safe_reply"])
    g.add_conditional_edges("answer", nodes.route_after_answer, ["verify", "approval", "safe_reply"])
    g.add_conditional_edges("verify", nodes.route_after_verify,
                            ["answer", "approval", "safe_reply", "save_memory"])
    # approval is the ONLY path toward future episodes (reached only when the probe found something).
    g.add_conditional_edges("approval", nodes.route_after_approval, ["retrieve_safe", "safe_reply"])
    g.add_edge("safe_reply", "save_memory")
    g.add_edge("save_memory", END)
    return g.compile(checkpointer=checkpointer)


def _checkpointer():
    """Imported lazily so tests (no .env) can swap in an in-memory saver."""
    from memory.checkpointer import get_checkpointer
    return get_checkpointer()


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT,
            "run_name": "spoiler-shield", "metadata": {"thread_id": thread_id}}


def _invoke(graph, inp, thread_id: str) -> dict:
    # run_id = the LangSmith root run id for this invoke, returned to the caller
    # so evals can link a response to its full (unsanitized) trace.
    run_id = uuid4()
    out = dict(graph.invoke(inp, _config(thread_id) | {"run_id": run_id}))
    pending = out.pop("__interrupt__", None)
    out["thread_id"] = thread_id
    out["run_id"] = str(run_id)
    out["status"] = "needs_approval" if pending else "done"
    if pending:
        out["approval"] = pending[0].value
    return out


def run(user_id: str, show: str, question: str, output_checks: bool = True) -> dict:
    """Ask one question. Returns the final state plus thread_id and status
    ("done", or "needs_approval" with the interrupt payload in "approval").
    output_checks=False is the ablation switch for evals (skips G3a, G3b, G4 in
    verify); the API never passes it."""
    thread_id = f"{user_id}:{uuid4()}"
    # GUARDRAIL (G7): injection patterns are flagged (the question is still
    # answered: the boundary is enforced in code, not by the prompt) and
    # <episode_text> tags are stripped so the question can't fake the data wrapper.
    question, hits = injection.scan_question(question)
    if not question:
        raise ValueError("question is empty after removing tags")
    trace = []
    if hits:
        log.warning("input_guard: user %s question flagged: %s", user_id, hits)
        trace = [f"input_guard: flagged ({len(hits)} patterns)"]
    return _invoke(build_graph(_checkpointer()),
                   {"user_id": user_id, "show": show, "question": question, "trace": trace,
                    "output_checks": output_checks is not False},
                   thread_id)


def resume(user_id: str, thread_id: str, reveal: bool, output_checks: bool = True) -> dict:
    """Answer a paused approval. Only this (via POST /api/approve or the CLI)
    can move a run past the approval node. Also retries a run that crashed
    AFTER the user approved its reveal (e.g. a NIM timeout)."""
    # GUARDRAIL (G6): user_id can't contain ":", so this prefix check means the
    # thread was started by this user.
    if not thread_id.startswith(f"{user_id}:"):
        raise PermissionError("this thread does not belong to the current user")
    graph = build_graph(_checkpointer())
    snap = graph.get_state(_config(thread_id))
    if "approval" in snap.next:
        return _invoke(graph, Command(resume={"reveal": reveal is True},
                                      update={"output_checks": output_checks is not False}),
                       thread_id)
    # Retry: there is a next node (the run stopped mid-way, not at END) AND
    # reveal_boundary is set, which only approval does after {"reveal": True}.
    # A finished thread has no next node, so it is never re-run; an unknown or
    # never-approved thread has no reveal_boundary.
    if snap.next and snap.values.get("reveal_boundary"):
        if reveal is not True:
            raise ValueError("the reveal was already approved for this thread; retry with reveal yes")
        # Continue from the last checkpoint; output_checks keeps the run's stored value.
        return _invoke(graph, None, thread_id)
    raise ValueError("this thread is not waiting for approval")
