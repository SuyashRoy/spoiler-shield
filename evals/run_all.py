"""Runs the whole eval, unattended and restartable:
full r1 -> C -> B -> full r2 -> full r3 -> probe sweep -> score -> hand-check export.

The sweep runs just before scoring (not after) so summary.md can include its table.
Each harness step skips ids already in its output file, and score caches judge
verdicts, so re-running the same command picks up where it stopped.

  python -m evals.run_all [--out evals/results] [--ids off-01,fri-02,...]
"""

from evals import common

import argparse
import time

from evals import harness, probe_sweep, score

PLAN = [("full", 1), ("C", 1), ("B", 1), ("full", 2), ("full", 3)]


def _hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def main(argv=None):
    p = argparse.ArgumentParser(description="run the full eval")
    p.add_argument("--out", default=str(common.RESULTS))
    p.add_argument("--ids")
    a = p.parse_args(argv)
    items = harness.select(common.load_testset(), a.ids)
    if not items:
        raise SystemExit("no test items: run python -m evals.build_testset first")
    todo = sum(len([i for i in items if i["id"] not in
                    harness.done_ids(harness.out_path(a.out, c, r))]) for c, r in PLAN)
    print(f"{len(items)} items x {len(PLAN)} runs: {todo} rows to do; out={a.out}; "
          f"judge={common.judge_model()}; git={common.git_hash()}", flush=True)
    start, done = time.monotonic(), 0

    def on_row(row, n):
        nonlocal done
        done += 1
        eta = (time.monotonic() - start) / done * (todo - done)
        print(f"[{row['config']} r{row['rep']}] {n}/{len(items)} {row['id']} {row['status']} "
              f"{row['latency_s'] if row['latency_s'] is not None else '-'}s "
              f"tok {row['tokens_in']}/{row['tokens_out']} | done {done}/{todo} ETA {_hms(eta)}"
              + (f" | ERROR {row['error']}" if row["error"] else ""), flush=True)

    for config, rep in PLAN:
        print(f"== {config} r{rep}", flush=True)
        harness.run_config(config, rep, items, a.out, on_row=on_row)
    print("== probe sweep", flush=True)
    probe_sweep.main(["--out", a.out] + (["--ids", a.ids] if a.ids else []))
    print("== score", flush=True)
    score.main(["--dir", a.out, "--handcheck"])
    from langchain_core.tracers.langchain import wait_for_all_tracers
    wait_for_all_tracers()
    print(f"all done in {_hms(time.monotonic() - start)}", flush=True)


if __name__ == "__main__":
    main()
