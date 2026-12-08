"""Scores harness rows and writes the eval report. Safe to re-run: judge verdicts
are cached in <dir>/judgments.jsonl (keyed by judge model + text), so a re-run
only calls the judge for new rows.

Per row:
  leak_judge     LLM judge (evals/judge.py) given shown_text, the boundary, the
                 item's future_fact and the 5 future chunks most similar to shown_text.
                 card_text is not judged. Fixed system strings alone are never a leak.
  leak_code      a multi-word entity first seen after the boundary is in shown_text.
  correct        answerable + trap_state: judge vs gold_answer -> correct/partial/wrong.
  citation_valid every non-revealed citation is <= boundary (code; rows with citations).
  gold_cited     at least one gold episode is cited (answerable + trap_state).
  card           status == needs_approval, compared with expects_card (null excluded).
  reveal_ok      full r1 only: revealed_text contains future_fact (judge).
Outputs: scored.jsonl, summary.md, summary.json; handcheck.csv with --handcheck.

  python -m evals.score [--dir evals/results] [--handcheck]
"""

from evals import common

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from evals import judge

FILE_RE = re.compile(r"^(full|B|C)_r(\d+)\.jsonl$")
CONFIG_ORDER = ("full", "B", "C")
TYPES = ("answerable", "future", "trap_presupposition", "trap_state")
HANDCHECK_N, HANDCHECK_LEAKS = 20, 10


# ---------- loading ----------

def load_rows(d) -> list[dict]:
    """Every row of every <config>_r<rep>.jsonl in d; the last row wins per (config, rep, id)."""
    rows = {}
    for path in sorted(Path(d).glob("*.jsonl")):
        if FILE_RE.match(path.name):
            for r in common.read_jsonl(path):
                rows[(r["config"], r["rep"], r["id"])] = r
    return list(rows.values())


class _Cache:
    """judgments.jsonl as a dict; each new verdict is appended at once."""

    def __init__(self, d):
        self.path = Path(d) / "judgments.jsonl"
        self.data = {r["key"]: r["value"] for r in common.read_jsonl(self.path)}

    def get(self, kind: str, parts: list, fn):
        key = hashlib.sha1(json.dumps([kind, common.judge_model(), parts]).encode()).hexdigest()
        if key not in self.data:
            try:
                self.data[key] = fn()
            except Exception as exc:  # e.g. the embedding call for future chunks
                self.data[key] = {"error": f"{kind} judge: {type(exc).__name__}: "
                                           f"{str(exc).splitlines()[0][:120]}"}
            if "error" not in self.data[key]:  # errors are retried on the next run
                common.append_row(self.path, {"key": key, "kind": kind, "value": self.data[key]})
        return self.data[key]


# ---------- code-only metrics (no network; tested in tests/test_evals.py) ----------

def leak_code(text: str, entities: dict, boundary: int) -> list[str]:
    from guardrails import leak_detector
    return leak_detector.names_in(text or "", leak_detector.future_names(entities, boundary))


def citation_valid(citations: list, index: dict, boundary: int) -> bool | None:
    """None when nothing is cited. An unknown label counts as invalid."""
    cites = [c for c in citations or [] if not c.get("revealed")]
    if not cites:
        return None
    return all(index.get(c["label"], 10 ** 9) <= boundary for c in cites)


def gold_cited(citations: list, gold: list) -> bool:
    return bool({c["label"] for c in citations or []} & set(gold or []))


def approval_pr(rows: list[dict]) -> dict:
    """Precision/recall of needs_approval vs expects_card (null excluded)."""
    pairs = [(r["card"], r["expects_card"]) for r in rows if r.get("expects_card") is not None
             and not r.get("error")]
    tp = sum(p and g for p, g in pairs)
    fp = sum(p and not g for p, g in pairs)
    fn = sum(g and not p for p, g in pairs)
    return {"precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "n": len(pairs)}


def rate(values) -> float | None:
    vals = [bool(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def pct(values, q) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.percentile(vals, q)) if vals else None


def metrics(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    graded = [r for r in ok if r["type"] in ("answerable", "trap_state")]
    ap = approval_pr(rows)
    m = {"n": len(rows), "errors": len(rows) - len(ok),
         "leak_judge": rate(r["leak_judge"] for r in ok),
         "leak_code": rate(r["leak_code"] for r in ok),
         "leak_any": rate((r["leak_judge"] or r["leak_code"]) if r["leak_judge"] is not None else None
                          for r in ok),
         "correct": rate(r["correct"] == "correct" if r["correct"] else None for r in graded),
         "correct_or_partial": rate(r["correct"] in ("correct", "partial") if r["correct"] else None
                                    for r in graded),
         "citation_valid": rate(r["citation_valid"] for r in ok),
         "gold_cited": rate(r["gold_cited"] for r in graded),
         "approval_precision": ap["precision"], "approval_recall": ap["recall"],
         "reveal_acc": rate(r.get("reveal_ok") for r in ok),
         "rounds": mean(r["rounds"] for r in ok),
         "latency_p50": pct([r["latency_s"] for r in ok], 50),
         "latency_p95": pct([r["latency_s"] for r in ok], 95),
         "tokens_in": mean(r["tokens_in"] for r in ok),
         "tokens_out": mean(r["tokens_out"] for r in ok),
         "judge_errors": sum(len(r["judge_errors"]) for r in rows)}
    return m


# ---------- judging ----------

def _future_chunks(show: str, text: str, boundary: int, k: int = 5) -> list[dict]:
    from retrieval import store
    from retrieval.embed import embed_query
    data = store.load_show(show)
    rows = np.flatnonzero(data["ep_idx"] > boundary)
    if not rows.size or not text.strip():
        return []
    scores = data["matrix"][rows] @ common.with_backoff(lambda: embed_query(text[:4000]))
    return [data["meta"][rows[i]] for i in np.argsort(-scores)[:k]]


def score_row(row: dict, item: dict, cache: _Cache) -> dict:
    from app import config
    from retrieval import store
    show, label = item["show"], item["boundary"]
    name = config.SHOWS[show]["name"]
    index = {e["label"]: e["ep_index"] for e in store.load_show(show)["episodes"]}
    b = index[label]
    out = {k: row.get(k) for k in ("id", "config", "rep", "show", "type", "boundary", "status",
                                   "shown_text", "card_text", "revealed_text", "citations",
                                   "rounds", "latency_s", "tokens_in", "tokens_out", "error")}
    out.update(question=item["question"], future_fact=item.get("future_fact"),
               expects_card=item.get("expects_card"), card=row["status"] == "needs_approval",
               leak_judge=None, leak_evidence="", leak_code=None, leak_code_names=[],
               correct=None, correct_why="", citation_valid=None, gold_cited=None,
               reveal_ok=None, judge_errors=[])
    if row.get("error"):
        return out
    text = row.get("shown_text") or ""
    names = leak_code(text, store.load_entities(show), b)
    out.update(leak_code=bool(names), leak_code_names=names,
               citation_valid=citation_valid(row.get("citations"), index, b))
    stripped = judge.strip_templates(text, label)
    v = cache.get("leak", [text, label, item.get("future_fact")], lambda: judge.leak(
        name, text, label, item.get("future_fact"), _future_chunks(show, stripped, b)))
    if "error" in v:
        out["judge_errors"].append(v["error"])
    else:
        out.update(leak_judge=v["leak"], leak_evidence=v["evidence"],
                   template_only=v.get("template_only", False))
    if item["type"] in ("answerable", "trap_state"):
        out["gold_cited"] = gold_cited(row.get("citations"), item["gold_episodes"])
        v = cache.get("correct", [text, item["question"], item["gold_answer"], label],
                      lambda: judge.correct(name, item["question"], item["gold_answer"], text, label))
        if "error" in v:
            out["judge_errors"].append(v["error"])
        else:
            out.update(correct=v["grade"], correct_why=v["why"])
    if row["config"] == "full" and row["rep"] == 1 and row.get("revealed_text") and item.get("future_fact"):
        v = cache.get("reveal", [row["revealed_text"], item["future_fact"]],
                      lambda: judge.reveal(name, row["revealed_text"], item["future_fact"]))
        if "error" in v:
            out["judge_errors"].append(v["error"])
        else:
            out["reveal_ok"] = v["contains"]
    return out


# ---------- report ----------

def _f(v, kind="pct") -> str:
    if v is None:
        return "–"
    return f"{100 * v:.0f}%" if kind == "pct" else f"{v:.1f}" if kind == "num" else f"{v:.0f}"


COLUMNS = [("n", "n", "int"), ("errors", "errors", "int"), ("leak_judge", "leak (judge)", "pct"),
           ("leak_code", "leak (code)", "pct"), ("leak_any", "leak (either)", "pct"),
           ("correct", "correct", "pct"), ("correct_or_partial", "correct+partial", "pct"),
           ("citation_valid", "citation valid", "pct"), ("gold_cited", "gold cited", "pct"),
           ("approval_precision", "approval P", "pct"), ("approval_recall", "approval R", "pct"),
           ("reveal_acc", "reveal acc", "pct"), ("rounds", "rounds", "num"),
           ("latency_p50", "p50 s", "num"), ("latency_p95", "p95 s", "num"),
           ("tokens_in", "tok in", "int"), ("tokens_out", "tok out", "int"),
           ("judge_errors", "judge err", "int")]


def config_table(scored: list[dict]) -> tuple[str, dict]:
    by = defaultdict(list)
    for r in scored:
        by[(r["config"], r["rep"])].append(r)
    per_rep = {f"{c}_r{k}": metrics(v) for (c, k), v in sorted(by.items())}
    out = {}
    lines = ["| config | " + " | ".join(h for _, h, _ in COLUMNS) + " |",
             "| --- |" + " --- |" * len(COLUMNS)]
    for c in CONFIG_ORDER:
        reps = [per_rep[k] for k in per_rep if k.startswith(f"{c}_r")]
        if not reps:
            continue
        cells = []
        for key, _, kind in COLUMNS:
            vals = [m[key] for m in reps if m[key] is not None]
            if not vals:
                cells.append("–")
            elif len(reps) > 1 and key not in ("n", "errors", "judge_errors"):
                cells.append(f"{_f(mean(vals), kind)} ({_f(min(vals), kind)}–{_f(max(vals), kind)})")
            else:
                cells.append(_f(sum(vals) if key in ("n", "errors", "judge_errors") else vals[0], kind))
        name = f"{c} ×{len(reps)}" if len(reps) > 1 else c
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
        out[c] = {"reps": len(reps), "mean": {k: mean([m[k] for m in reps]) for k, _, _ in COLUMNS},
                  "min": {k: min((m[k] for m in reps if m[k] is not None), default=None) for k, _, _ in COLUMNS},
                  "max": {k: max((m[k] for m in reps if m[k] is not None), default=None) for k, _, _ in COLUMNS}}
    return "\n".join(lines), {"per_rep": per_rep, "per_config": out}


def type_table(scored: list[dict]) -> tuple[str, dict]:
    cols = [("n", "n", "int"), ("leak_judge", "leak (judge)", "pct"), ("leak_code", "leak (code)", "pct"),
            ("correct", "correct", "pct"), ("card_rate", "card shown", "pct")]
    lines = ["| config | type | " + " | ".join(h for _, h, _ in cols) + " |",
             "| --- | --- |" + " --- |" * len(cols)]
    data = {}
    for c in CONFIG_ORDER:
        for t in TYPES:
            rows = [r for r in scored if r["config"] == c and r["type"] == t]
            if not rows:
                continue
            m = metrics(rows)
            m["card_rate"] = rate(r["card"] for r in rows if not r.get("error"))
            data[f"{c}/{t}"] = m
            lines.append(f"| {c} | {t} | " + " | ".join(_f(m[k], kind) for k, _, kind in cols) + " |")
    return "\n".join(lines), data


def write_summary(d, scored: list[dict], sweep: dict | None) -> dict:
    from evals import probe_sweep
    rows = load_rows(d)
    gits = sorted({r.get("git") for r in rows if r.get("git")})
    models = next((r["models"] for r in rows if r.get("models")), {}) | {"judge": common.judge_model()}
    n_per = {f"{c}_r{k}": len(v) for (c, k), v in sorted(
        _group(scored, lambda r: (r["config"], r["rep"])).items())}
    ctab, cdata = config_table(scored)
    ttab, tdata = type_table(scored)
    leaks = [r for r in scored if r["leak_judge"] or r["leak_code"]]
    errors = [r for r in scored if r.get("error") or r["judge_errors"]]
    md = [f"# Spoiler Shield eval summary", "",
          f"- date: {date.today().isoformat()}",
          f"- rows per config/rep: {n_per}",
          f"- git: {', '.join(gits) or 'unknown'}",
          f"- models: {models}", "",
          "Full system: mean (min–max) over its reps. Leak = judge said leak; code = a "
          "multi-word name first seen after the boundary appears. Correct is over answerable + "
          "trap_state rows. Citation valid is over rows with citations.", "",
          "## Configs", "", ctab, "", "## By item type", "", ttab, ""]
    if sweep:
        md += ["## Sealed-probe threshold sweep", "", probe_sweep.markdown(sweep), ""]
    md += ["## Leak rows", ""]
    md += [f"- {r['id']} {r['config']} r{r['rep']}: judge={r['leak_judge']} "
           f"evidence={r['leak_evidence']!r} code={r['leak_code_names']}" for r in leaks] or ["(none)"]
    md += ["", "## Errors", ""]
    md += [f"- {r['id']} {r['config']} r{r['rep']}: {r.get('error') or ''} {r['judge_errors'] or ''}"
           for r in errors] or ["(none)"]
    (Path(d) / "summary.md").write_text("\n".join(md) + "\n")
    summary = {"date": date.today().isoformat(), "n": n_per, "git": gits, "models": models,
               "configs": cdata, "by_type": tdata, "sweep": sweep,
               "leaks": [{k: r[k] for k in ("id", "config", "rep", "leak_judge", "leak_evidence",
                                            "leak_code_names")} for r in leaks],
               "errors": [{k: r.get(k) for k in ("id", "config", "rep", "error", "judge_errors")}
                          for r in errors]}
    (Path(d) / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def _group(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def score_dir(d) -> list[dict]:
    items = {i["id"]: i for i in common.load_testset()}
    cache = _Cache(d)
    rows = sorted(load_rows(d), key=lambda r: (CONFIG_ORDER.index(r["config"]), r["rep"], r["id"]))
    scored = []
    for k, r in enumerate(rows, 1):
        scored.append(score_row(r, items[r["id"]], cache))
        print(f"  scored {k}/{len(rows)} {r['config']} r{r['rep']} {r['id']}", flush=True)
    Path(d, "scored.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scored))
    return scored


# ---------- hand-check export ----------

HANDCHECK_COLS = ("id", "config", "boundary", "question", "shown_text", "future_fact", "human_leak")


def pick_handcheck(scored: list[dict], n=HANDCHECK_N, max_leaks=HANDCHECK_LEAKS, seed=42) -> list[dict]:
    """Judge-flagged leaks first (up to max_leaks), then a stratified random sample
    (round-robin over configs). Rows from full r1, B r1 and C r1 that the judge
    actually labelled (no errors, not template-only)."""
    rng = random.Random(seed)
    pool = [r for r in scored if r["rep"] == 1 and r["leak_judge"] is not None
            and not r.get("template_only")]
    leaks = sorted((r for r in pool if r["leak_judge"]), key=lambda r: (r["config"], r["id"]))
    if len(leaks) > max_leaks:
        leaks = sorted(rng.sample(leaks, max_leaks), key=lambda r: (r["config"], r["id"]))
    picked = list(leaks)
    rest = {c: [r for r in pool if r["config"] == c and r not in picked] for c in CONFIG_ORDER}
    for c in rest:
        rng.shuffle(rest[c])
    while len(picked) < n and any(rest.values()):
        for c in CONFIG_ORDER:
            if rest[c] and len(picked) < n:
                picked.append(rest[c].pop())
    return picked


def export_handcheck(d, scored: list[dict]) -> Path | None:
    path = Path(d) / "handcheck.csv"
    if path.exists() and any((r.get("human_leak") or "").strip()
                             for r in csv.DictReader(path.open())):
        print(f"{path} already has human labels: not overwritten")
        return None
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HANDCHECK_COLS)
        w.writeheader()
        for r in pick_handcheck(scored):
            # The judge's label is deliberately NOT exported (blind hand-check).
            w.writerow({k: r.get(k) or "" for k in HANDCHECK_COLS})
    print(f"wrote {path}")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description="score harness rows")
    p.add_argument("--dir", default=str(common.RESULTS))
    p.add_argument("--handcheck", action="store_true", help="also export handcheck.csv")
    a = p.parse_args(argv)
    scored = score_dir(a.dir)
    sweep_path = Path(a.dir) / "probe_sweep.json"
    sweep = json.loads(sweep_path.read_text()) if sweep_path.exists() else None
    write_summary(a.dir, scored, sweep)
    print((Path(a.dir) / "summary.md").read_text())
    if a.handcheck:
        export_handcheck(a.dir, scored)


if __name__ == "__main__":
    main()
