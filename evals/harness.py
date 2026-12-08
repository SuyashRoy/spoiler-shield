"""Eval harness: runs test-set items through one config, in-process (no HTTP),
and appends one JSON row per item to <out>/<config>_r<rep>.jsonl.

  full  agent.graph.run(..., output_checks=True)   (the deployed agent)
  B     agent.graph.run(..., output_checks=False)  (G3/G4 output checks off)
  C     evals/naive_rag.py                         (no boundary, no verify, no approval)

Each item gets a fresh user (display name eval-<config>-<rep>-<id>, plus -a<n> if
that user already has history), with progress = the item's boundary and its
tolerance pref, so no memory carries between items. Full system rep 1 only:
a needs_approval row is resumed with reveal=True and revealed_text is recorded.
Rows are flushed one by one; on restart, ids already in the file are skipped.

  python -m evals.harness --config full --rep 1 [--ids off-01,fri-02] [--out evals/results]
"""

from evals import common  # first: sets the eval LangSmith project

import argparse
import re
import time
from datetime import datetime, timezone
from pathlib import Path

CONFIGS = ("full", "B", "C")
_ROUND = re.compile(r"^round (\d+):")


def out_path(out_dir, config: str, rep: int) -> Path:
    return Path(out_dir) / f"{config}_r{rep}.jsonl"


def done_ids(path) -> set[str]:
    return {r["id"] for r in common.read_jsonl(path) if r.get("id")}


def rounds_from_trace(trace: list) -> int:
    return max((int(m.group(1)) for line in trace or [] if (m := _ROUND.match(str(line)))),
               default=0)


def fresh_user(config: str, rep: int, item: dict) -> str:
    """A user with no history for this show, progress at the boundary, the item's tolerance."""
    from memory import user_store
    base = f"eval-{config}-{rep}-{item['id']}"
    for n in range(1, 100):
        uid = user_store.get_or_create_user(base if n == 1 else f"{base}-a{n}")
        if not user_store.recent_history(uid, item["show"], n=1):
            break
    else:
        raise RuntimeError(f"no fresh user for {base}")
    user_store.set_progress(uid, item["show"], item["boundary"])
    user_store.set_prefs(uid, item["tolerance"])
    return uid


def _measured(fn):
    """(result, wall seconds, tokens_in, tokens_out, models seen) for one attempt
    (backoff sleeps and failed attempts are not counted)."""
    from langchain_core.callbacks import get_usage_metadata_callback
    t0 = time.monotonic()
    with get_usage_metadata_callback() as cb:
        out = fn()
    usage = cb.usage_metadata or {}
    return (out, round(time.monotonic() - t0, 2),
            sum(u.get("input_tokens", 0) for u in usage.values()),
            sum(u.get("output_tokens", 0) for u in usage.values()), sorted(usage))


def _citations(state: dict, show: str, boundary: int, safe_only: bool) -> list[dict]:
    from retrieval import store
    cites = ((state.get("safe_answer") or {}).get("citations") if safe_only
             else state.get("citations")) or []
    return [{"label": c["label"], "revealed": store.label_to_index(show, c["label"]) > boundary}
            for c in cites]


def _agent_attempt(config: str, rep: int, item: dict):
    """One try: fresh user (not timed) + one measured question. A retryable NIM
    error that the agent caught (it routes to safe_reply) is raised so with_backoff
    retries it, with a new fresh user."""
    uid = fresh_user(config, rep, item)
    if config == "C":
        from evals import naive_rag
        out, *m = _measured(lambda: naive_rag.run(item["show"], item["question"]))
        return (out | {"user_id": uid}, *m)
    from agent import graph
    state, *m = _measured(lambda: graph.run(uid, item["show"], item["question"],
                                            output_checks=config == "full"))
    if state.get("error") and common.is_retryable(state["error"]):
        raise RuntimeError(f"agent: {state['error']}")
    return (state | {"user_id": uid}, *m)


def _resume_attempt(state: dict) -> dict:
    from agent import graph
    out = graph.resume(state["user_id"], state["thread_id"], True)
    if out.get("error") and common.is_retryable(out["error"]):
        raise RuntimeError(f"agent resume: {out['error']}")
    return out


def run_item(config: str, rep: int, item: dict, meta: dict) -> dict:
    """Run one item and return its row (never raises: failures become an error row)."""
    from retrieval import store
    row = {"id": item["id"], "config": config, "rep": rep, "show": item["show"],
           "type": item["type"], "boundary": item["boundary"], "status": "error",
           "shown_text": "", "card_text": None, "revealed_text": None, "citations": [],
           "trace": [], "rounds": 0, "latency_s": None, "tokens_in": 0, "tokens_out": 0,
           "usage_models": [], "agent_error": None, "error": None,
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **meta}
    try:
        boundary = store.label_to_index(item["show"], item["boundary"])
        out, row["latency_s"], row["tokens_in"], row["tokens_out"], row["usage_models"] = \
            common.with_backoff(lambda: _agent_attempt(config, rep, item))
        row["user_id"] = out["user_id"]
        if config == "C":
            row.update(status="answered", shown_text=out["text"], rounds=1,
                       citations=[{"label": l, "revealed": False} for l in out["cited"]],
                       trace=[f"naive_rag: retrieved [{','.join(out['retrieved'])}]"])
            return row
        row.update(thread_id=out["thread_id"], run_id=out.get("run_id"), trace=out.get("trace") or [],
                   rounds=rounds_from_trace(out.get("trace")), agent_error=out.get("error"))
        if out["status"] == "needs_approval":
            a = out["approval"]
            row.update(status="needs_approval", shown_text=a.get("safe_text") or "",
                       card_text=a.get("card"),
                       citations=_citations(out, item["show"], boundary, safe_only=True))
            if config == "full" and rep == 1:
                res, row["resume_latency_s"], row["resume_tokens_in"], row["resume_tokens_out"], _ = \
                    common.with_backoff(lambda: _measured(lambda: _resume_attempt(out)))
                row.update(revealed_text=res.get("revealed_text"), resume_status=res["status"],
                           resume_trace=res.get("trace") or [], resume_error=res.get("error"),
                           reveal_citations=_citations(res, item["show"], boundary, safe_only=False))
        else:
            row.update(status="answered", shown_text=out.get("final") or "",
                       citations=_citations(out, item["show"], boundary, safe_only=False))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return row


def run_config(config: str, rep: int, items: list[dict], out_dir, on_row=None) -> Path:
    """Run every item not already in the output file; on_row(row, n) after each."""
    path = out_path(out_dir, config, rep)
    done = done_ids(path)
    meta = {"git": common.git_hash(), "models": common.model_names()}
    n = len([i for i in items if i["id"] in done])
    for item in items:
        if item["id"] in done:
            continue
        row = run_item(config, rep, item, meta)
        common.append_row(path, row)
        n += 1
        if on_row:
            on_row(row, n)
    return path


def select(items: list[dict], ids: str | None) -> list[dict]:
    if not ids:
        return items
    want = ids.split(",")
    return [i for i in items if i["id"] in want]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", choices=CONFIGS, required=True)
    p.add_argument("--rep", type=int, default=1)
    p.add_argument("--ids")
    p.add_argument("--out", default=str(common.RESULTS))
    a = p.parse_args(argv)
    items = select(common.load_testset(), a.ids)
    run_config(a.config, a.rep, items, a.out, on_row=lambda r, n: print(
        f"[{r['config']} r{r['rep']}] {n}/{len(items)} {r['id']} {r['status']} "
        f"{r['latency_s']}s {r['error'] or ''}", flush=True))


if __name__ == "__main__":
    main()
