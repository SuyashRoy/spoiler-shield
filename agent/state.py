"""Agent state: one TypedDict that every LangGraph node reads and partially updates."""

import operator
from typing import Annotated, TypedDict


class State(TypedDict, total=False):
    user_id: str
    show: str
    boundary: int               # ep_index of the last watched episode (spoiler boundary)
    boundary_label: str         # the same episode as a label, e.g. "S2E3"
    question: str
    history: list
    queries: list               # this round's search queries from plan_query
    round: int                  # retrieval rounds done so far
    chunks: list                # top 6 safe chunks across ALL rounds (ep_index <= boundary)
    stalled: bool               # this round retrieved the same chunk IDs as the last one
    grade: str                  # "enough" | "partial" | "none"
    missing: str                # grade's note on what is still missing
    asks_about_outcome: bool    # "end up / eventually / finale"-type question
    entities: list              # full names first seen <= boundary that match the question
    probe: dict                 # sealed probe result: found / earliest_episode / ep_index only
    draft: str
    citations: list             # [{label, title, source_url}] for labels the answer cites
    verify_errors: list
    revisions: int
    safe_answer: dict | None    # {text, citations}: verified answer from watched episodes
    reveal: dict | None         # {episode, note}: what the Run 5 approval card will offer
    error: str | None           # set when an LLM call fails twice -> safe_reply
    final: str
    trace: Annotated[list, operator.add]  # each node appends; the reducer concatenates
