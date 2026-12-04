"""Developer CLI to inspect retrieval and tune PROBE_THRESHOLD.

python -m retrieval.debug --show succession --progress S2E3 --q "who is Greg" [--scores] [--threshold 0.4]

--scores prints future-episode scores. That helper lives ONLY in this file:
nothing the agent imports can return scores of future chunks.
"""

import argparse

import numpy as np

from retrieval import store
from retrieval.boundary import retrieve_safe
from retrieval.embed import embed_query
from retrieval.sealed_probe import probe


def _future_scores(slug: str, query_vec: np.ndarray, boundary: int, n: int = 5) -> list[tuple[str, float]]:
    """DEBUG ONLY: best n future (label, score) pairs. Never used by the agent."""
    show = store.load_show(slug)
    rows = np.flatnonzero(show["ep_idx"] > boundary)
    scores = show["matrix"][rows] @ query_vec
    top = np.argsort(-scores)[:n]
    return [(show["meta"][rows[i]]["label"], float(scores[i])) for i in top]


def main() -> None:
    from app import config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", required=True, choices=sorted(config.SHOWS))
    parser.add_argument("--progress", required=True, help='last watched episode, e.g. "S2E3"')
    parser.add_argument("--q", required=True, help="the question")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=None,
                        help=f"probe threshold (default PROBE_THRESHOLD={config.PROBE_THRESHOLD})")
    parser.add_argument("--scores", action="store_true", help="also print the 5 best future scores")
    args = parser.parse_args()

    boundary = store.label_to_index(args.show, args.progress)
    qvec = embed_query(args.q)
    threshold = config.PROBE_THRESHOLD if args.threshold is None else args.threshold

    print(f"{args.show} progress {args.progress} (ep_index {boundary}) | q: {args.q}\n")
    print("Safe top-k:")
    results = retrieve_safe(args.show, qvec, boundary, k=args.k)
    for r in results:
        print(f"  {r['label']:<7} {r['score']:.4f}  {r['text'][:80]}")
    print(f"\nProbe (threshold {threshold}): {probe(args.show, qvec, boundary, threshold)}")

    if args.scores:
        best_safe = f"{results[0]['score']:.4f} ({results[0]['label']})" if results else "n/a"
        print(f"\nBest safe score: {best_safe}")
        print("Top 5 future scores (DEBUG ONLY):")
        for label, score in _future_scores(args.show, qvec, boundary):
            print(f"  {label:<7} {score:.4f}")


if __name__ == "__main__":
    main()
