"""Command-line runner for the agent graph and the user's progress/prefs.

python -m agent.cli progress set --user NAME --show succession --label S2E3
python -m agent.cli progress get --user NAME --show succession
python -m agent.cli prefs set --user NAME --tolerance strict|mild
python -m agent.cli ask --user NAME --show succession "Who is Greg?"
python -m agent.cli resume --user NAME --thread ID --reveal yes|no

progress/prefs call memory.user_store directly; the agent has no tool for them.
"""

import argparse
import sys


def _print_result(state: dict, user: str) -> None:
    print(f"\nthread: {state['thread_id']}")
    if state["status"] == "needs_approval":
        a = state["approval"]
        if a.get("safe_text"):
            print(f"\n{a['safe_text']}")
        # strict: the card hides episode and distance; mild: the card names them.
        print(f"\nNEEDS APPROVAL: {a['card']}")
        print(f"  python -m agent.cli resume --user '{user}' --thread {state['thread_id']} --reveal yes|no")
    else:
        if state.get("revealed"):  # safe part first, then the revealed part (UI blurs it)
            if state.get("safe_answer"):
                print(f"\n{state['safe_answer']['text']}")
            print(f"\n[REVEALED — goes past your progress]\n{state['revealed_text']}")
        else:
            print(f"\n{state['final']}")
        print("\nCitations:")
        for c in state.get("citations") or []:
            print(f"  [{c['label']}] {c['title']}  {c['source_url']}")
            if c.get("plot_url"):
                print(f"      Plot: Wikipedia  {c['plot_url']}")
        if not state.get("citations"):
            print("  (none)")
    print("\nTrace:")
    for line in state["trace"]:
        print(f"  {line}")


def main() -> None:
    from app import config  # loads .env, so LangSmith tracing turns on from env vars

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    prog = sub.add_parser("progress").add_subparsers(dest="action", required=True)
    p_set = prog.add_parser("set")
    p_get = prog.add_parser("get")
    for p in (p_set, p_get):
        p.add_argument("--user", required=True)
        p.add_argument("--show", required=True, choices=sorted(config.SHOWS))
    p_set.add_argument("--label", required=True, help='last watched episode, e.g. "S2E3"')

    prefs = sub.add_parser("prefs").add_subparsers(dest="action", required=True)
    pr_set = prefs.add_parser("set")
    pr_set.add_argument("--user", required=True)
    pr_set.add_argument("--tolerance", required=True, choices=["strict", "mild"])

    ask = sub.add_parser("ask")
    ask.add_argument("--user", required=True)
    ask.add_argument("--show", required=True, choices=sorted(config.SHOWS))
    ask.add_argument("question")

    res = sub.add_parser("resume")
    res.add_argument("--user", required=True)
    res.add_argument("--thread", required=True)
    res.add_argument("--reveal", required=True, choices=["yes", "no"])
    args = parser.parse_args()
    try:
        _dispatch(args)
    except (PermissionError, ValueError) as e:
        # Expected refusals (another user's thread, no progress set, bad label,
        # thread not waiting): one clean line for logs and the video, no traceback.
        kind = "denied" if isinstance(e, PermissionError) else "error"
        print(f"{kind}: {e}", file=sys.stderr)
        sys.exit(1)


def _dispatch(args) -> None:
    from memory import user_store
    user_id = user_store.get_or_create_user(args.user)

    if args.cmd == "progress":
        if args.action == "set":
            p = user_store.set_progress(user_id, args.show, args.label)
        else:
            p = user_store.get_progress(user_id, args.show)
        print(f"user_id: {user_id}")
        print(f"{args.show}: {p['label']} (ep_index {p['ep_index']})" if p else f"{args.show}: not set")
        return
    if args.cmd == "prefs":
        user_store.set_prefs(user_id, args.tolerance)
        print(f"user_id: {user_id}\nspoiler_tolerance: {args.tolerance}")
        return

    from langchain_core.tracers.langchain import wait_for_all_tracers

    from agent.graph import resume, run
    try:
        if args.cmd == "ask":
            state = run(user_id, args.show, args.question)
        else:
            state = resume(user_id, args.thread, args.reveal == "yes")
    finally:
        # LangSmith uploads in a background thread; flush it before the process
        # exits or the last trace can be lost.
        wait_for_all_tracers()
    _print_result(state, args.user)


if __name__ == "__main__":
    main()
