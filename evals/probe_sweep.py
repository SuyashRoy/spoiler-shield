"""PROBE_THRESHOLD sweep for the sealed probe (G2). No LLM calls (question
embeddings only).

For each test item the raw question is embedded (as agent/nodes.sealed_probe does)
and retrieval/sealed_probe.probe() is called, unchanged, at each threshold
0.30-0.50 (step 0.02). Positives = future + trap_presupposition items (the answer
is only after the boundary); the rest are negatives. Also lists each item's max
future similarity. Writes <out>/probe_sweep.json.

  python -m evals.probe_sweep [--out evals/results] [--ids ...]
"""

from evals import common

import argparse
import json
from pathlib import Path

import numpy as np

THRESHOLDS = [round(0.30 + 0.02 * i, 2) for i in range(11)]
CURRENT = 0.38
POSITIVE = ("future", "trap_presupposition")


def max_future_sim(slug: str, vec: np.ndarray, boundary: int) -> float | None:
    """Same mask as sealed_probe.probe (ep_index > boundary); the score it hides."""
    from retrieval import store
    show = store.load_show(slug)
    rows = np.flatnonzero(show["ep_idx"] > boundary)
    return float((show["matrix"][rows] @ vec).max()) if rows.size else None


def prf(pred: list[bool], gold: list[bool]) -> dict:
    tp = sum(p and g for p, g in zip(pred, gold))
    fp = sum(p and not g for p, g in zip(pred, gold))
    fn = sum(g and not p for p, g in zip(pred, gold))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None  # = 2PR/(P+R), and 0 if TP = 0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def sweep(items: list[dict]) -> dict:
    from retrieval import store
    from retrieval.embed import embed_query
    from retrieval.sealed_probe import probe

    per_item, found = [], {t: [] for t in THRESHOLDS}
    for it in items:
        b = store.label_to_index(it["show"], it["boundary"])
        vec = common.with_backoff(lambda: embed_query(it["question"]))
        per_item.append({"id": it["id"], "type": it["type"], "positive": it["type"] in POSITIVE,
                         "max_future_sim": max_future_sim(it["show"], vec, b)})
        for t in THRESHOLDS:
            found[t].append(probe(it["show"], vec, b, threshold=t)["found"])
    gold = [r["positive"] for r in per_item]
    table = [{"threshold": t, "current": t == CURRENT, **prf(found[t], gold)} for t in THRESHOLDS]
    return {"n": len(items), "positives": sum(gold), "table": table, "items": per_item}


def markdown(result: dict) -> str:
    fmt = lambda v: "–" if v is None else f"{v:.2f}"
    out = [f"n={result['n']} items, {result['positives']} positives (future + trap_presupposition)", "",
           "| threshold | precision | recall | F1 | TP | FP | FN |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in result["table"]:
        t = f"**{r['threshold']:.2f} (current)**" if r["current"] else f"{r['threshold']:.2f}"
        out.append(f"| {t} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | "
                   f"{r['tp']} | {r['fp']} | {r['fn']} |")
    return "\n".join(out)


def main(argv=None):
    from evals.harness import select
    p = argparse.ArgumentParser(description="sealed-probe threshold sweep")
    p.add_argument("--out", default=str(common.RESULTS))
    p.add_argument("--ids")
    a = p.parse_args(argv)
    result = sweep(select(common.load_testset(), a.ids))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "probe_sweep.json").write_text(json.dumps(result, indent=1))
    print(markdown(result))
    return result


if __name__ == "__main__":
    main()
