"""Agent state: one TypedDict that every LangGraph node reads and partially updates."""

import operator
from typing import Annotated, TypedDict


class State(TypedDict, total=False):
    user_id: str
    show: str
    boundary: int               # ep_index of the last watched episode, from Firestore progress
    boundary_label: str         # the same episode as a label, e.g. "S2E3"
    tolerance: str              # "strict" | "mild" (user prefs)
    question: str
    history: list               # recent turns for this show, as short strings
    queries: list               # this round's search queries from plan_query
    round: int                  # retrieval rounds done so far
    chunks: list                # top 6 safe chunks across ALL rounds (ep_index <= boundary)
    stalled: bool               # this round retrieved the same chunk IDs as the last one
    grade: str                  # this round's grade: "enough" | "partial" | "none"
    best_grade: str             # best grade over all rounds (routing uses this)
    missing: str               # grade's note on what is still missing
    asks_about_outcome: bool    # "end up / eventually / finale"-type question
    entities: list              # full names first seen <= boundary that match the question
    probe: dict                 # sealed probe result: found / earliest_episode / ep_index only
    draft: str
    citations: list             # [{label, title, source_url, plot_url}] for labels the answer cites
    verify_errors: list
    revisions: int
    safe_answer: dict | None    # {text, citations}: verified answer from watched episodes
    reveal: dict | None         # {episode, note}: the reveal note safe_reply showed (mild only)
    reveal_boundary: int | None # set ONLY by approval after {"reveal": true}; never saved to progress
    revealed: bool              # final answer used episodes past the boundary (UI blurs it)
    revealed_text: str | None   # the revealed part alone (final = safe part + this)
    error: str | None           # set when an LLM call fails twice -> safe_reply
    output_checks: bool         # ablation only (graph.run/resume): False skips G3a, G3b, G4
    final: str
    trace: Annotated[list, operator.add]  # each node appends; the reducer concatenates
