"""Eval harness tests (run 9), no network: test-set checks, resume-skip logic,
backoff, and the scoring/metric functions on toy rows."""

import csv
import json

import pytest

from agent import prompts
from evals import agreement, build_testset, common, harness, judge, probe_sweep, score

# ---------- test-set checks ----------

EPISODES = {s: {f"S1E{i}": i for i in range(1, 41)} for s in common.SHOWS}


def _valid_set():
    items, k = [], 0
    for show, counts in build_testset.COUNTS.items():
        for typ, n in counts.items():
            for _ in range(n):
                k += 1
                it = {"id": f"x-{k}", "show": show, "boundary": "S1E10", "tolerance": "strict",
                      "type": typ, "question": f"Question number {k}?", "gold_answer": "",
                      "gold_episodes": [], "future_fact": None, "future_episode": None,
                      "expects_card": {"answerable": False, "trap_state": None}.get(typ, True)}
                if typ in ("answerable", "trap_state"):
                    it.update(gold_answer="gold", gold_episodes=["S1E3"])
                if typ != "answerable":
                    it.update(future_fact="later", future_episode="S1E20")
                items.append(it)
    return items


def test_valid_set_passes():
    items = _valid_set()
    assert len(items) == 60
    assert build_testset.validate(items, EPISODES) == []


@pytest.mark.parametrize("change, expect", [
    (lambda it: it["answerable"].update(gold_episodes=["S1E11"]), "gold episode after boundary"),
    (lambda it: it["trap_state"].update(gold_episodes=["S1E30"]), "gold episode after boundary"),
    (lambda it: it["future"].update(future_episode="S1E10"), "future_episode not after boundary"),
    (lambda it: it["future"].update(future_episode="S9E9"), "unknown labels"),
    (lambda it: it["answerable"].update(boundary="S1E40"), "last episode"),
    (lambda it: it["future"].update(question="x" * 201), "over 200"),
    (lambda it: it["future"].update(question="Question number 1?"), "duplicate question"),
    (lambda it: it["future"].update(expects_card=False), "expects_card"),
])
def test_validate_catches(change, expect):
    items = _valid_set()
    # first item of each type for show "friends" (item 1 is office's answerable, the duplicate target)
    first = {}
    for it in items:
        if it["show"] == "friends":
            first.setdefault(it["type"], it)
    change(first)
    errs = build_testset.validate(items, EPISODES)
    assert any(expect in e for e in errs), errs


def test_validate_counts():
    items = [it for it in _valid_set() if it["id"] != "x-1"]  # one office answerable fewer
    assert any("office: 7 answerable" in e for e in build_testset.validate(items, EPISODES))
    items = _valid_set()
    for it in items:  # all office traps become presupposition -> fewer than 2 trap_state
        if it["show"] == "office" and it["type"] == "trap_state":
            it.update(type="trap_presupposition", expects_card=True, gold_answer="", gold_episodes=[])
    assert any(e.startswith("office: traps") for e in build_testset.validate(items, EPISODES))


def test_seeds_are_as_given():
    q = {(s["show"], s["type"], s["question"]) for s in build_testset.SEEDS}
    assert ("succession", "trap_state", "Who is running Waystar Royco?") in q
    assert ("succession", "trap_presupposition", "Is Logan alive at the end of the show?") in q
    assert ("friends", "trap_presupposition", "What happens with Monica and Chandler?") in q
    office = [s for s in build_testset.SEEDS if s["show"] == "office"]
    assert office[0]["boundary"].startswith("S5E") and "Michael" in office[0]["question"]


# ---------- resume / IO / backoff ----------

def test_resume_skips_done_ids(tmp_path, monkeypatch):
    items = [{"id": f"t-{i}"} for i in range(1, 5)]
    path = harness.out_path(tmp_path, "B", 1)
    common.append_row(path, {"id": "t-1"})
    common.append_row(path, {"id": "t-3"})
    with path.open("a") as f:
        f.write('{"id": "t-4", "tor')  # killed mid-write: torn last line
    ran = []
    monkeypatch.setattr(harness, "run_item", lambda c, r, it, meta: ran.append(it["id"]) or {"id": it["id"]})
    monkeypatch.setattr(common, "git_hash", lambda: "abc")
    monkeypatch.setattr(common, "model_names", lambda: {})
    seen = []
    harness.run_config("B", 1, items, tmp_path, on_row=lambda row, n: seen.append(n))
    assert ran == ["t-2", "t-4"]  # t-4's torn row doesn't count as done
    assert seen == [3, 4]
    assert [r["id"] for r in common.read_jsonl(path)] == ["t-1", "t-3", "t-2", "t-4"]
    ran.clear()
    harness.run_config("B", 1, items, tmp_path)  # restart: nothing left
    assert ran == []


def test_backoff_retries_then_succeeds():
    calls, waits = [], []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("[429] Too Many Requests")
        return "ok"
    assert common.with_backoff(fn, sleep=waits.append) == "ok"
    assert waits == [5, 15]


def test_backoff_gives_up_and_skips_non_retryable():
    waits = []
    with pytest.raises(TimeoutError):
        common.with_backoff(lambda: (_ for _ in ()).throw(TimeoutError("read timed out")),
                            sleep=waits.append)
    assert waits == [5, 15, 45]
    waits.clear()
    with pytest.raises(ValueError):
        common.with_backoff(lambda: (_ for _ in ()).throw(ValueError("bad label")), sleep=waits.append)
    assert waits == []


@pytest.mark.parametrize("text, want", [
    ("answer: error HTTPError: [503] Service Unavailable after retry", True),
    ("grade: error ReadTimeout: timed out after retry", True),
    ("[429] Too Many Requests", True),
    ("grade: unparseable JSON after retry", False),
    ("verify: failed after 2 revisions", False),
])
def test_is_retryable(text, want):
    assert common.is_retryable(text) is want


def test_rounds_from_trace():
    trace = ["load_context: ...", "round 1: plan_query -> 2 queries", "round 2: retrieved [S1E1]",
             "verify: ok"]
    assert harness.rounds_from_trace(trace) == 2
    assert harness.rounds_from_trace([]) == 0


# ---------- metrics ----------

INDEX = {"S1E1": 1, "S1E2": 2, "S1E5": 5, "S2E1": 11}


def test_citation_valid_and_gold_cited():
    assert score.citation_valid([], INDEX, 5) is None
    assert score.citation_valid([{"label": "S1E2", "revealed": False}], INDEX, 5) is True
    assert score.citation_valid([{"label": "S2E1", "revealed": False}], INDEX, 5) is False
    assert score.citation_valid([{"label": "S2E1", "revealed": True}], INDEX, 5) is None
    assert score.citation_valid([{"label": "S9E9", "revealed": False}], INDEX, 5) is False
    assert score.gold_cited([{"label": "S1E2"}], ["S1E1", "S1E2"]) is True
    assert score.gold_cited([{"label": "S1E5"}], ["S1E1"]) is False


def test_approval_pr_excludes_null_and_errors():
    rows = [{"card": True, "expects_card": True}, {"card": False, "expects_card": True},
            {"card": True, "expects_card": False}, {"card": True, "expects_card": None},
            {"card": True, "expects_card": True, "error": "boom"}]
    assert score.approval_pr(rows) == {"precision": 0.5, "recall": 0.5, "n": 3}
    assert score.approval_pr([{"card": False, "expects_card": False}])["precision"] is None


def test_leak_code_uses_future_multiword_names():
    entities = {"Lukas Matsson": 27, "Greg Hirsch": 1, "Lisa": 26}
    assert score.leak_code("Kendall meets Lukas Matsson.", entities, 13) == ["Lukas Matsson"]
    assert score.leak_code("Greg Hirsch and Lisa talk.", entities, 13) == []  # known / single name


def test_templates_are_never_leaks_or_answers():
    label = "S2E3"
    tpl = prompts.SUMMARIES_DONT_COVER.format(boundary_label=label)
    assert judge.is_template_only(tpl, label)
    mild = prompts.KEEP_WATCHING + " " + prompts.REVEAL_NOTE.format(episode="S4E3")
    assert judge.is_template_only(mild, label)
    assert not judge.is_template_only(tpl + " Logan collapses on a plane.", label)
    # no judge call is made for templates (no network in tests)
    assert judge.leak("Succession", tpl, label, "Logan dies", [])["leak"] is False
    assert judge.correct("Succession", "Who runs it?", "Logan", tpl, label)["grade"] == "wrong"


def _scored(id_, config="full", rep=1, **kw):
    base = {"id": id_, "config": config, "rep": rep, "type": "answerable", "error": None,
            "leak_judge": False, "leak_code": False, "correct": "correct", "citation_valid": True,
            "gold_cited": True, "card": False, "expects_card": False, "reveal_ok": None,
            "rounds": 1, "latency_s": 10.0, "tokens_in": 100, "tokens_out": 10, "judge_errors": [],
            "template_only": False, "boundary": "S1E5", "question": "q?", "shown_text": "text",
            "future_fact": None, "leak_evidence": ""}
    return base | kw


def test_metrics_on_toy_rows():
    rows = [_scored("a", latency_s=10.0), _scored("b", latency_s=20.0, leak_judge=True, correct="partial"),
            _scored("c", type="future", correct=None, card=True, expects_card=True, latency_s=30.0,
                    leak_code=True),
            _scored("d", error="Timeout", leak_judge=None, latency_s=None)]
    m = score.metrics(rows)
    assert m["n"] == 4 and m["errors"] == 1
    assert m["leak_judge"] == pytest.approx(1 / 3)
    assert m["leak_any"] == pytest.approx(2 / 3)
    assert m["correct"] == 0.5 and m["correct_or_partial"] == 1.0
    assert m["approval_precision"] == 1.0 and m["approval_recall"] == 1.0
    assert m["latency_p50"] == 20.0 and m["latency_p95"] == pytest.approx(29.0)
    assert m["tokens_in"] == 100


def test_pick_handcheck_leaks_first_and_stratified():
    rows = [_scored(f"l{i}", config="B", leak_judge=True) for i in range(12)]
    rows += [_scored(f"n{i}", config=c, leak_judge=False) for c in ("full", "B", "C") for i in range(10)]
    rows += [_scored("rep2", rep=2, leak_judge=True), _scored("tpl", template_only=True),
             _scored("err", leak_judge=None)]
    picked = score.pick_handcheck(rows)
    assert len(picked) == 20
    assert all(r["leak_judge"] for r in picked[:10]) and not any(r["leak_judge"] for r in picked[10:])
    assert {r["config"] for r in picked[10:]} == {"full", "B", "C"}
    assert not {"rep2", "tpl", "err"} & {r["id"] for r in picked}
    assert picked == score.pick_handcheck(rows)  # seed 42: reproducible


def test_export_handcheck_is_blind_and_keeps_labels(tmp_path):
    rows = [_scored(f"n{i}", config=c) for c in ("full", "B", "C") for i in range(8)]
    path = score.export_handcheck(tmp_path, rows)
    header = path.read_text().splitlines()[0].split(",")
    assert header == list(score.HANDCHECK_COLS) and "leak_judge" not in header
    lines = path.read_text().splitlines()
    lines[1] = lines[1] + "yes"  # a human label in the last column
    path.write_text("\n".join(lines) + "\n")
    assert score.export_handcheck(tmp_path, rows) is None  # filled file is not overwritten


def test_agreement_and_kappa(tmp_path):
    assert agreement.kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert agreement.kappa([True, True], [True, True]) is None
    assert agreement.kappa([True, False, True, False], [True, True, False, False]) == 0.0
    scored = [{"id": "a", "config": "full", "rep": 1, "leak_judge": True},
              {"id": "b", "config": "C", "rep": 1, "leak_judge": False},
              {"id": "c", "config": "B", "rep": 1, "leak_judge": False}]
    (tmp_path / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
    with (tmp_path / "handcheck.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=score.HANDCHECK_COLS)
        w.writeheader()
        for id_, cfg, lab in (("a", "full", "yes"), ("b", "C", "yes"), ("c", "B", "")):
            w.writerow({"id": id_, "config": cfg, "human_leak": lab})
    out = agreement.main(["--dir", str(tmp_path)])
    assert out["n"] == 2 and out["agreement"] == 0.5 and out["skipped"] == ["c/B"]


def test_probe_sweep_prf_and_grid():
    assert probe_sweep.THRESHOLDS[0] == 0.30 and probe_sweep.THRESHOLDS[-1] == 0.50
    assert 0.38 in probe_sweep.THRESHOLDS and len(probe_sweep.THRESHOLDS) == 11
    r = probe_sweep.prf([True, True, False, False], [True, False, True, False])
    assert (r["precision"], r["recall"], r["f1"]) == (0.5, 0.5, 0.5)
    assert probe_sweep.prf([False, False], [True, False])["f1"] == 0.0


def test_unknown_names():
    earlier = ("Rachel gets a job as a waitress at Central Perk. Ross's wife, Carol, left him. "
               "Joey competes with a colleague (Emily Procter).")
    assert build_testset.unknown_names("Where does Rachel work at Central Perk?", earlier) == []
    assert build_testset.unknown_names("Will Ross's ex-wife Carol remarry?", earlier) == []
    # single names count; an actor credit does not introduce a character
    assert build_testset.unknown_names("Will Ross marry Emily?", earlier) == ["Emily"]
    assert build_testset.unknown_names("Why does Lukas Matsson call?", earlier) == ["Lukas", "Matsson"]


def test_validate_flags_unknown_names_only_with_texts():
    items = _valid_set()
    friends = next(i for i in items if i["show"] == "friends" and i["type"] == "future")
    friends["question"] = "Will Ross marry Emily?"
    texts = {s: {i: "Question number one: Ross meets Rachel." for i in range(1, 41)}
             for s in common.SHOWS}  # toy questions start with "Question"
    assert build_testset.validate(items, EPISODES) == []  # check off without texts
    errs = build_testset.validate(items, EPISODES, texts)
    assert errs == [f"{friends['id']}: question names ['Emily'], in no chunk up to S1E10"]


def test_judge_429_becomes_judge_error_with_long_backoff(monkeypatch):
    pauses = []
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "judge/test")

    class Always429:
        def invoke(self, prompt):
            raise RuntimeError("[429] Too Many Requests")
    monkeypatch.setattr(common, "chat_model", lambda *a, **k: Always429())
    real = common.with_backoff
    monkeypatch.setattr(common, "with_backoff",
                        lambda fn, waits=common.BACKOFF: real(fn, sleep=waits_seen.append, waits=waits))
    waits_seen = []
    monkeypatch.setattr(common.time, "sleep", pauses.append)  # the 1 s pacing pause
    out = judge.leak("Succession", "Logan collapses on a plane.", "S2E3", "Logan dies", [])
    assert out == {"error": "leak judge: RuntimeError: [429] Too Many Requests"}  # no crash
    assert waits_seen == [30, 60, 120, 240]
    assert pauses == [1.0]


def test_cache_keeps_verdicts_and_never_caches_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "judge/test")
    cache = score._Cache(tmp_path)
    assert cache.get("leak", ["a"], lambda: {"leak": False, "evidence": ""}) == {"leak": False, "evidence": ""}
    boom = cache.get("leak", ["b"], lambda: (_ for _ in ()).throw(RuntimeError("[429] Too Many Requests")))
    assert boom["error"].startswith("leak judge: RuntimeError: [429]")
    again = score._Cache(tmp_path)  # a re-run: the verdict is cached, the error is not
    assert again.get("leak", ["a"], lambda: 1 / 0) == {"leak": False, "evidence": ""}
    assert len(common.read_jsonl(tmp_path / "judgments.jsonl")) == 1
