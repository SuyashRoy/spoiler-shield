"""Cost estimate from the eval results: per question, per session, per week.

Token counts come from evals/results/summary.json (full config, mean over its
reps) and, for the reveal, from the resume_* columns of full_r1.jsonl (the only
rep that ran reveals). Prices are constants below; every one is an assumption
or an estimate (see docs/EVAL_REPORT.md, section 7). No network calls.

  python -m evals.cost [--dir evals/results]
"""

import argparse
import json
from pathlib import Path

# --- LLM prices, USD per 1M tokens (assumption: NIM's hosted endpoint was free
# for this project). Third-party listed rates, Dec 2026: Lightning = highest
# OpenRouter provider (CoreWeave); Super = Together AI / DeepInfra via getdeploying.
# summary.json does not split tokens by model, so the low bound prices all of
# them at the primary model's rate and the high bound at the judge model's rate.
LOW = {"name": "all tokens at Lightning 30B rate", "in": 0.07, "out": 0.20}
HIGH = {"name": "all tokens at Super 120B rate", "in": 0.15, "out": 0.50}

# --- Usage assumptions
QUESTIONS_PER_SESSION = 5
REVEALS_PER_SESSION = 1
USERS = 100
SESSIONS_PER_USER_PER_WEEK = 3

# --- Cloud Run (estimate; request-based billing, min-instances 0, 1 vCPU, 1 GiB)
RUN_VCPU_S = 0.000024      # USD per vCPU-second
RUN_GIB_S = 0.0000025      # USD per GiB-second
RUN_REQ = 0.40 / 1e6       # USD per request
RUN_FREE_VCPU_S_MONTH = 180_000
RUN_FREE_GIB_S_MONTH = 360_000
RUN_FREE_REQ_MONTH = 2_000_000
VCPU, GIB = 1, 1

# --- Firestore (estimate; ops per request are an assumption, not measured)
FS_READS_PER_REQ = 20
FS_WRITES_PER_REQ = 30
FS_READ = 0.06 / 100_000   # USD per document read
FS_WRITE = 0.18 / 100_000  # USD per document write
FS_FREE_READS_DAY = 50_000
FS_FREE_WRITES_DAY = 20_000

WEEKS_PER_MONTH = 52 / 12


def llm_cost(tok_in: float, tok_out: float, price: dict) -> float:
    return tok_in / 1e6 * price["in"] + tok_out / 1e6 * price["out"]


def main(argv=None):
    p = argparse.ArgumentParser(description="cost estimate from eval results")
    p.add_argument("--dir", default=str(Path(__file__).parent / "results"))
    d = Path(p.parse_args(argv).dir)

    summary = json.loads((d / "summary.json").read_text())
    full = summary["configs"]["per_config"]["full"]["mean"]
    q_in, q_out = full["tokens_in"], full["tokens_out"]
    p95_s = full["latency_p95"]
    reveals = [r for r in map(json.loads, (d / "full_r1.jsonl").read_text().splitlines())
               if r.get("resume_tokens_in") is not None]
    r_in = sum(r["resume_tokens_in"] for r in reveals) / len(reveals)
    r_out = sum(r["resume_tokens_out"] for r in reveals) / len(reveals)

    sessions = USERS * SESSIONS_PER_USER_PER_WEEK
    reqs = sessions * (QUESTIONS_PER_SESSION + REVEALS_PER_SESSION)

    print(f"tokens per question (full, mean of {summary['configs']['per_config']['full']['reps']} reps, "
          f"n={int(full['n'])} each): in {q_in:.0f}, out {q_out:.0f}")
    print(f"tokens per reveal (full_r1, n={len(reveals)}): in {r_in:.0f}, out {r_out:.0f}")
    print(f"week: {USERS} users x {SESSIONS_PER_USER_PER_WEEK} sessions = {sessions} sessions, "
          f"{reqs} requests\n")

    print("| item | low | high |")
    print("| --- | --- | --- |")
    rows = {}
    for key, price in (("low", LOW), ("high", HIGH)):
        q = llm_cost(q_in, q_out, price)
        r = llm_cost(r_in, r_out, price)
        s = QUESTIONS_PER_SESSION * q + REVEALS_PER_SESSION * r
        rows[key] = (q, r, s, s * sessions)
    labels = ("LLM per question", "LLM per reveal", "LLM per session (5 q + 1 reveal)",
              f"LLM per week ({sessions} sessions)")
    for i, label in enumerate(labels):
        print(f"| {label} | ${rows['low'][i]:.5f} | ${rows['high'][i]:.5f} |")

    # Cloud Run: bill each request for its p95 in-process time (conservative).
    vcpu_s = reqs * p95_s * VCPU
    gib_s = reqs * p95_s * GIB
    run_paygo = vcpu_s * RUN_VCPU_S + gib_s * RUN_GIB_S + reqs * RUN_REQ
    run_free = (vcpu_s * WEEKS_PER_MONTH <= RUN_FREE_VCPU_S_MONTH
                and gib_s * WEEKS_PER_MONTH <= RUN_FREE_GIB_S_MONTH
                and reqs * WEEKS_PER_MONTH <= RUN_FREE_REQ_MONTH)
    run_week = 0.0 if run_free else run_paygo
    print(f"| Cloud Run per week ({vcpu_s:,.0f} vCPU-s at p95 {p95_s:.1f} s; "
          f"{'within' if run_free else 'over'} free tier; ${run_paygo:.2f} without it) "
          f"| ${run_week:.2f} | ${run_paygo:.2f} |")

    reads, writes = reqs * FS_READS_PER_REQ, reqs * FS_WRITES_PER_REQ
    fs_paygo = reads * FS_READ + writes * FS_WRITE
    fs_free = reads / 7 <= FS_FREE_READS_DAY and writes / 7 <= FS_FREE_WRITES_DAY
    fs_week = 0.0 if fs_free else fs_paygo
    print(f"| Firestore per week ({reads:,} reads, {writes:,} writes; "
          f"{'within' if fs_free else 'over'} free quota; ${fs_paygo:.2f} without it) "
          f"| ${fs_week:.2f} | ${fs_paygo:.2f} |")

    low_total = rows["low"][3] + run_week + fs_week
    high_total = rows["high"][3] + run_paygo + fs_paygo
    print(f"| **Total per week** (low: free tiers apply; high: no free tiers) "
          f"| **${low_total:.2f}** | **${high_total:.2f}** |")


if __name__ == "__main__":
    main()
