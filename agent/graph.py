"""Builds the LangGraph agent (v1: no memory, no approval) and a run() helper."""

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from agent import nodes
from agent.state import State


@lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(State)
    for name in ("load_context", "plan_query", "retrieve_safe", "grade", "sealed_probe",
                 "answer", "verify", "safe_reply", "save_memory"):
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "load_context")
    g.add_edge("load_context", "plan_query")
    g.add_conditional_edges("plan_query", nodes.route_after_plan, ["retrieve_safe", "safe_reply"])
    g.add_conditional_edges("retrieve_safe", nodes.route_after_retrieve, ["grade", "sealed_probe"])
    g.add_conditional_edges("grade", nodes.route_after_grade,
                            ["answer", "plan_query", "sealed_probe", "safe_reply"])
    g.add_conditional_edges("sealed_probe", nodes.route_after_probe, ["answer", "safe_reply"])
    g.add_conditional_edges("answer", nodes.route_after_answer, ["verify", "safe_reply"])
    g.add_conditional_edges("verify", nodes.route_after_verify,
                            ["answer", "safe_reply", "save_memory"])
    g.add_edge("safe_reply", "save_memory")
    g.add_edge("save_memory", END)
    return g.compile()


def run(show: str, boundary: int, question: str, user_id: str = "cli") -> State:
    """Run one question. Worst case is ~20 steps (3 rounds + probe + 3 answer/verify),
    close to LangGraph's default limit of 25, so allow 40."""
    return build_graph().invoke(
        {"user_id": user_id, "show": show, "boundary": boundary, "question": question,
         "history": [], "trace": []},
        {"recursion_limit": 40, "run_name": "spoiler-shield",
         "metadata": {"show": show, "boundary": boundary}})
