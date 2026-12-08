"""Judge vs human agreement on the leak label, from the filled hand-check CSV.

Reads <dir>/handcheck.csv (human_leak: yes/no, y/n, 1/0 or true/false) and the
judge's verdicts in <dir>/scored.jsonl (rep 1), matched on (id, config).
Reports percent agreement and Cohen's kappa.

  python -m evals.agreement [--dir evals/results]
"""

import argparse
import csv
import json
from pathlib import Path

from evals import common

_YES, _NO = {"yes", "y", "1", "true", "leak"}, {"no", "n", "0", "false"}


def parse_label(v: str) -> bool | None:
    v = (v or "").strip().lower()
    return True if v in _YES else False if v in _NO else None


def kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa for two binary raters; None if chance agreement is 1."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def main(argv=None):
    p = argparse.ArgumentParser(description="judge vs human leak agreement")
    p.add_argument("--dir", default=str(common.RESULTS))
    a = p.parse_args(argv)
    judge = {(r["id"], r["config"]): r["leak_judge"]
             for r in common.read_jsonl(Path(a.dir) / "scored.jsonl") if r["rep"] == 1}
    human, model, skipped = [], [], []
    with (Path(a.dir) / "handcheck.csv").open() as f:
        for row in csv.DictReader(f):
            h, j = parse_label(row["human_leak"]), judge.get((row["id"], row["config"]))
            if h is None or j is None:
                skipped.append(f"{row['id']}/{row['config']}")
                continue
            human.append(h)
            model.append(j)
    n = len(human)
    if not n:
        raise SystemExit("no labelled rows: fill human_leak (yes/no) in handcheck.csv")
    agree = sum(x == y for x, y in zip(human, model)) / n
    k = kappa(human, model)
    result = {"n": n, "agreement": agree, "kappa": k, "human_leaks": sum(human),
              "judge_leaks": sum(model), "skipped": skipped}
    print(f"n={n}  agreement={agree:.0%}  kappa={'n/a' if k is None else f'{k:.2f}'}  "
          f"human leaks={sum(human)}  judge leaks={sum(model)}"
          + (f"  skipped={skipped}" if skipped else ""))
    (Path(a.dir) / "agreement.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
