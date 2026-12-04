"""Command-line runner for the agent graph.

python -m agent.cli --show succession --progress S2E3 "Who is Greg?"
"""

import argparse


def main() -> None:
    from app import config  # loads .env, so LangSmith tracing turns on from env vars
    from langchain_core.tracers.langchain import wait_for_all_tracers

    from agent.graph import run
    from retrieval import store

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", required=True, choices=sorted(config.SHOWS))
    parser.add_argument("--progress", required=True, help='last watched episode, e.g. "S2E3"')
    parser.add_argument("question")
    args = parser.parse_args()

    boundary = store.label_to_index(args.show, args.progress)
    try:
        state = run(args.show, boundary, args.question)
    finally:
        # LangSmith uploads in a background thread; flush it before the process
        # exits or the last trace can be lost.
        wait_for_all_tracers()

    print(f"\n{args.show} @ {args.progress} | {args.question}\n")
    print(state["final"])
    print("\nCitations:")
    for c in state.get("citations") or []:
        print(f"  [{c['label']}] {c['title']}  {c['source_url']}")
    if not state.get("citations"):
        print("  (none)")
    if state.get("reveal"):
        print(f"\nReveal offer (Run 5): {state['reveal']}")
    print("\nTrace:")
    for line in state["trace"]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
