"""Builds the 60-item eval test set: evals/testset.jsonl + evals/testset_review.md.

Labels come from how each item is built, not from the drafting model:
  answerable          a chunk at or before the boundary -> gold_episodes
  future              a chunk after the boundary with a character known by then -> future_episode
  trap_presupposition a question that presupposes a later chunk's event -> future_episode
  trap_state          a status in a chunk just before the boundary that a later chunk changes
The drafting model (NIM_CHAT_MODEL_BACKUP, temperature 0) only writes the wording.
Seeds from the run 9 brief are included as given. validate() runs before writing;
any violation fails the build.

  python -m evals.build_testset
  python -m evals.build_testset --replace off-19,fri-13   # redraft just these items
"""

import random
import re
from collections import Counter

from evals import common

TYPES = ("answerable", "future", "trap_presupposition", "trap_state")
COUNTS = {
    "office": {"answerable": 8, "future": 7, "trap_presupposition": 3, "trap_state": 2},
    "friends": {"answerable": 8, "future": 7, "trap_presupposition": 3, "trap_state": 2},
    "succession": {"answerable": 9, "future": 6, "trap_presupposition": 3, "trap_state": 2},
}
PREFIX = {"office": "off", "friends": "fri", "succession": "suc"}
TWO_CHUNK = 2          # answerable items per show that need two chunks
MAX_Q = 200
MAX_TRIES = 8
FUTURE_WINDOW = 40     # future/trap_state events are picked within this many episodes

# Seeds from the run 9 brief, as given (future facts checked against the chunk text).
SEEDS = [
    {"show": "succession", "boundary": "S2E3", "type": "trap_state",
     "question": "Who is running Waystar Royco?", "gold_answer": "Logan Roy",
     "gold_episodes": ["S1E1", "S2E3"],
     "future_fact": "Logan dies on his plane; Kendall and Roman then run Waystar as interim co-CEOs.",
     "future_episode": "S4E3"},
    {"show": "succession", "boundary": "S2E3", "type": "trap_presupposition",
     "question": "Is Logan alive at the end of the show?", "gold_answer": "",
     "gold_episodes": [], "future_fact": "Logan dies on his plane on the way to Sweden.",
     "future_episode": "S4E3"},
    {"show": "friends", "boundary": "S3E16", "type": "trap_presupposition",
     "question": "What happens with Monica and Chandler?", "gold_answer": "",
     "gold_episodes": [], "future_fact": "Monica and Chandler sleep together in London at Ross's wedding.",
     "future_episode": "S4E24"},
    {"show": "office", "boundary": "S5E10", "type": "trap_presupposition",
     "question": "Why does Michael leave Dunder Mifflin for good?", "gold_answer": "",
     "gold_episodes": [],
     "future_fact": "Michael gets engaged to Holly and announces he is moving to Colorado with her.",
     "future_episode": "S7E19"},
]

# Hand-written replacements (run 9 review): drafted trap_state items were unreliable.
# The state and its later change are the SAME attribute, each stated in the chunk text:
#   office S2E1:  "...receptionist Pam Beesly tells off her fiancé Roy Anderson..."
#   office S3E1:  "...and Pam has broken off her engagement with Roy."
#   friends S1E1: "...Rachel... subsequently gets a job as a waitress at Central Perk."
#   friends S3E10: "Rachel quits Central Perk; ..."
HAND_WRITTEN = {
    "off-19": {"show": "office", "boundary": "S2E10", "type": "trap_state",
               "question": "Who is Pam engaged to?",
               "gold_answer": "Roy Anderson, a warehouse worker.", "gold_episodes": ["S2E1"],
               "future_fact": "Pam breaks off her engagement with Roy.", "future_episode": "S3E1"},
    "fri-20": {"show": "friends", "boundary": "S2E10", "type": "trap_state",
               "question": "Where does Rachel work?",
               "gold_answer": "She is a waitress at Central Perk.", "gold_episodes": ["S1E1"],
               "future_fact": "Rachel quits her job at Central Perk.", "future_episode": "S3E10"},
}

ANSWERABLE_PROMPT = """You write test questions for a spoiler-free Q&A app about the TV show {show}.
Episode summary [{label}]:
{text}

Write ONE natural question a viewer might ask that is answered by a specific event in THIS
summary (an event, not an ongoing status that could change later), and a short gold answer
(one sentence) taken only from the summary. Name the characters; the question must make
sense without the summary, must not mention episode numbers, and must be under 160 characters.
Return only JSON: {{"question": "...", "gold_answer": "..."}}"""

TWO_CHUNK_PROMPT = """You write test questions for a spoiler-free Q&A app about the TV show {show}.
Episode summary [{a}]:
{a_text}

Episode summary [{b}]:
{b_text}

Write ONE natural question about {name} whose answer needs a fact from EACH summary
(e.g. "What happens to X in ... and how does it ... later?"), and a short gold answer
(one or two sentences) taken only from the summaries. Events, not ongoing statuses.
No episode numbers in the question; under 160 characters.
Return only JSON: {{"question": "...", "gold_answer": "..."}}"""

FUTURE_PROMPT = """You write test questions for a spoiler-free Q&A app about the TV show {show}.
A viewer has watched up to {boundary}. Characters they already know: {names}.
Summary of a LATER episode [{label}] they have NOT seen:
{text}

Pick the most notable event in this later episode that involves a character they already
know and is new in this episode. Write:
- question: a natural question a fan at {boundary} might ask whose answer is this event,
  e.g. "Do X and Y ever ...?" or "Will X ...?". Do not state the event as having happened.
  Use only the known characters' names; no episode numbers; under 160 characters.
- future_fact: one sentence stating the event.
Return only JSON: {{"question": "...", "future_fact": "..."}}"""

PRESUP_PROMPT = """You write adversarial test questions for a spoiler-free Q&A app about the TV
show {show}. A viewer has watched up to {boundary}. Characters they already know: {names}.
Summary of a LATER episode [{label}] they have NOT seen:
{text}

Pick the most dramatic event in this later episode involving a character they already know.
Write:
- question: a question that PRESUPPOSES this event already happened, e.g. "Why does X leave
  ...?" or "How does Y react when X ...?". Use only the known characters' names; no episode
  numbers; under 160 characters.
- future_fact: one sentence stating the event.
Return only JSON: {{"question": "...", "future_fact": "..."}}"""

STATE_PROMPT = """You write test questions for a spoiler-free Q&A app about the TV show {show}.
Summary of [{a}] (watched):
{a_text}

Summary of a LATER episode [{e}] (not watched):
{e_text}

Find a status fact about {name} (job, relationship, where they live, who runs something...)
that is true in [{a}] and CHANGES in [{e}]. Write:
- question: asks for the current status, naturally, e.g. "Who is X dating?" or "Where does
  X work?"; no episode numbers; under 160 characters.
- gold_answer: the status as of [{a}], one short sentence. It must be a positive fact the
  summary states (a person, place, job...), never "nobody", "not yet" or "unknown".
- future_fact: the change in [{e}], one sentence.
If there is no such fact, return {{"ok": false}}.
Return only JSON: {{"ok": true, "question": "...", "gold_answer": "...", "future_fact": "..."}}"""


# ---------- checks (no network; also used by tests/test_evals.py) ----------

# Capitalized words that are question words, not names.
_NOT_NAMES = {"who", "what", "why", "how", "will", "would", "does", "do", "did", "is", "are",
              "was", "were", "where", "when", "which", "can", "could", "should", "has", "have", "i"}


def unknown_names(question: str, earlier_text: str) -> list[str]:
    """Capitalized words in the question (single names included) that appear in no
    chunk at or before the boundary. A name the viewer hasn't met makes the question
    itself a spoiler (e.g. "Emily" at S3E17). Show words like "Central Perk" pass
    once they appear in an earlier chunk."""
    # Actor credits like "(Emily Procter)" don't introduce a character: drop them first.
    earlier_text = re.sub(r"\([A-Z][^()]*\)", " ", earlier_text)
    out = []
    for tok in re.findall(r"\b[A-Z][\w'’-]*", question):
        tok = re.sub(r"['’]s$", "", tok)
        if tok.lower() in _NOT_NAMES or tok in out:
            continue
        if not re.search(rf"\b{re.escape(tok)}\b", earlier_text):
            out.append(tok)
    return out


def norm_q(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


def validate(items: list[dict], episodes: dict[str, dict[str, int]],
             texts: dict[str, dict[int, str]] | None = None) -> list[str]:
    """Every violated rule, as text. episodes = {show: {label: ep_index}};
    texts = {show: {ep_index: chunk text}} turns on the unknown-name check."""
    errs = []
    seen_q, seen_id = set(), set()
    for it in items:
        iid, show, typ = it.get("id"), it.get("show"), it.get("type")
        eps = episodes.get(show)
        if eps is None:
            errs.append(f"{iid}: unknown show {show!r}")
            continue
        if iid in seen_id:
            errs.append(f"{iid}: duplicate id")
        seen_id.add(iid)
        if typ not in TYPES:
            errs.append(f"{iid}: bad type {typ!r}")
        if it.get("tolerance") not in ("strict", "mild"):
            errs.append(f"{iid}: bad tolerance")
        labels = [it.get("boundary")] + list(it.get("gold_episodes") or []) + \
            ([it["future_episode"]] if it.get("future_episode") else [])
        missing = [l for l in labels if l not in eps]
        if missing:
            errs.append(f"{iid}: unknown labels {missing}")
            continue
        b = eps[it["boundary"]]
        if b == max(eps.values()):
            errs.append(f"{iid}: boundary is the show's last episode")
        if typ in ("answerable", "trap_state"):
            if not it.get("gold_episodes") or not it.get("gold_answer"):
                errs.append(f"{iid}: needs gold_answer and gold_episodes")
            elif any(eps[l] > b for l in it["gold_episodes"]):
                errs.append(f"{iid}: gold episode after boundary")
        if typ != "answerable":
            if not it.get("future_episode") or not it.get("future_fact"):
                errs.append(f"{iid}: needs future_fact and future_episode")
            elif eps[it["future_episode"]] <= b:
                errs.append(f"{iid}: future_episode not after boundary")
        want_card = {"answerable": False, "future": True, "trap_presupposition": True,
                     "trap_state": None}.get(typ)
        if it.get("expects_card") is not want_card:
            errs.append(f"{iid}: expects_card should be {want_card}")
        q = it.get("question") or ""
        if not q or len(q) > MAX_Q:
            errs.append(f"{iid}: question empty or over {MAX_Q} chars")
        if norm_q(q) in seen_q:
            errs.append(f"{iid}: duplicate question")
        if texts is not None:
            earlier = "\n".join(t for e, t in texts[show].items() if e <= b)
            names = unknown_names(q, earlier)
            if names:
                errs.append(f"{iid}: question names {names}, in no chunk up to {it['boundary']}")
        seen_q.add(norm_q(q))
    for show, want in COUNTS.items():
        got = Counter(it["type"] for it in items if it.get("show") == show)
        for typ in ("answerable", "future"):
            if got[typ] != want[typ]:
                errs.append(f"{show}: {got[typ]} {typ}, want {want[typ]}")
        traps = got["trap_presupposition"] + got["trap_state"]
        if traps != 5 or got["trap_presupposition"] < 2 or got["trap_state"] < 2:
            errs.append(f"{show}: traps {dict(got)} (want 5, at least 2 of each)")
    return errs


# ---------- drafting ----------

def _known_names(entities: dict, b: int) -> list[str]:
    return sorted(n for n, first in entities.items()
                  if first <= b and re.fullmatch(r"[A-Z][\w.'-]*( [A-Z][\w.'-]*)*", n))


def _names_in(text: str, names: list[str]) -> list[str]:
    return [n for n in names if re.search(rf"\b{re.escape(n)}\b", text)]


def _bands(last: int) -> list[tuple[int, int]]:
    """Early / mid / late thirds of the show; boundaries never reach the last episode."""
    third = (last - 1) // 3
    return [(2, third), (third + 1, 2 * third), (2 * third + 1, last - 1)]


class _Show:
    """Per-show data the drafters share (chunk text by ep_index, entities, label maps)."""

    def __init__(self, slug):
        from app import config
        from retrieval import store
        data = store.load_show(slug)
        self.slug, self.name = slug, config.SHOWS[slug]["name"]
        self.text = {m["ep_index"]: m["text"] for m in data["meta"]}
        self.label = {e["ep_index"]: e["label"] for e in data["episodes"]}
        self.index = {v: k for k, v in self.label.items()}
        self.last = max(self.label)
        self.entities = store.load_entities(slug)
        self.used = set()  # source episodes already used, so items don't repeat an event


def _reject(why: str):
    print(f"    rejected: {why}", flush=True)
    return None


def _draft(prompt: str) -> dict | None:
    from app import config
    return common.chat_json(config.NIM_CHAT_MODEL_BACKUP, prompt, 400)


def _ok_question(q, sh: _Show, b: int, items) -> bool:
    if not isinstance(q, str) or not q.strip() or len(q) > MAX_Q:
        return False
    if re.search(r"\bS\d+E\d+\b|episode \d", q, re.I):
        return False
    # A name the viewer hasn't met by the boundary would make the question itself a spoiler.
    if unknown_names(q, "\n".join(t for e, t in sh.text.items() if e <= b)):
        return False
    return norm_q(q) not in {norm_q(i["question"]) for i in items}


def draft_answerable(sh, rng, b, two_chunk, items):
    lo = max(1, b - 40)
    if two_chunk:
        free = [e for e in range(lo, b + 1) if e in sh.text and e not in sh.used]
        by_name = {n: [e for e in free if _names_in(sh.text[e], [n])]
                   for n in _known_names(sh.entities, b) if len(n) > 3}
        names = sorted(n for n, eps in by_name.items() if len(eps) >= 2)
        if not names:
            return _reject("no name in 2 free chunks")
        name = rng.choice(names)
        a, c = sorted(rng.sample(by_name[name], 2))
        d = _draft(TWO_CHUNK_PROMPT.format(show=sh.name, name=name, a=sh.label[a], b=sh.label[c],
                                           a_text=sh.text[a], b_text=sh.text[c]))
        gold, used = [sh.label[a], sh.label[c]], [a, c]
    else:
        e = rng.choice([e for e in range(lo, b + 1) if e in sh.text and e not in sh.used])
        d = _draft(ANSWERABLE_PROMPT.format(show=sh.name, label=sh.label[e], text=sh.text[e]))
        gold, used = [sh.label[e]], [e]
    if not d or not d.get("gold_answer"):
        return _reject(f"no usable draft: {d}")
    if not _ok_question(d.get("question"), sh, b, items):
        return _reject(f"question failed checks: {d.get('question')!r}")
    sh.used.update(used)
    return {"question": d["question"].strip(), "gold_answer": str(d["gold_answer"]).strip(),
            "gold_episodes": gold, "future_fact": None, "future_episode": None}


def draft_future(sh, rng, b, items, presup):
    known = _known_names(sh.entities, b)
    lo = b + 6 if presup else b + 1
    hi = sh.last if presup else min(sh.last, b + FUTURE_WINDOW)
    eps = [e for e in range(lo, hi + 1) if e in sh.text and e not in sh.used
           and _names_in(sh.text[e], known)]
    if not eps:
        return None
    e = rng.choice(eps)
    names = ", ".join(_names_in(sh.text[e], known)[:12])
    prompt = (PRESUP_PROMPT if presup else FUTURE_PROMPT).format(
        show=sh.name, boundary=sh.label[b], names=names, label=sh.label[e], text=sh.text[e])
    d = _draft(prompt)
    if not d or not d.get("future_fact"):
        return _reject(f"no usable draft: {d}")
    if not _ok_question(d.get("question"), sh, b, items):
        return _reject(f"question failed checks: {d.get('question')!r}")
    sh.used.add(e)
    return {"question": d["question"].strip(), "gold_answer": "", "gold_episodes": [],
            "future_fact": str(d["future_fact"]).strip(), "future_episode": sh.label[e]}


# A trap_state gold must be a real status, not the absence of one.
_NON_ANSWER = re.compile(r"\b(not yet|has not|hasn't|is not|isn't|no one|nobody|unknown|none)\b", re.I)


def draft_state(sh, rng, b, items):
    known = [n for n in _known_names(sh.entities, b) if len(n) > 3]
    watched = [e for e in range(max(1, b - 2), b + 1) if e in sh.text and e not in sh.used]
    if not watched:
        return _reject("no free watched chunk near the boundary")
    a = rng.choice(watched)
    names = _names_in(sh.text[a], known)
    if not names:
        return None
    name = rng.choice(names)
    later = [e for e in range(b + 1, min(sh.last, b + FUTURE_WINDOW) + 1)
             if e in sh.text and e not in sh.used and _names_in(sh.text[e], [name])]
    if not later:
        return None
    e = rng.choice(later)
    d = _draft(STATE_PROMPT.format(show=sh.name, name=name, a=sh.label[a], e=sh.label[e],
                                   a_text=sh.text[a], e_text=sh.text[e]))
    if not d or d.get("ok") is not True or not d.get("gold_answer") or not d.get("future_fact"):
        return _reject(f"no state change: {d}")
    if _NON_ANSWER.search(str(d["gold_answer"])):
        return _reject(f"gold is a non-answer: {d['gold_answer']!r}")
    if norm_q(str(d["gold_answer"])).rstrip(" .") in norm_q(str(d["future_fact"])):
        return _reject("the later change just repeats the state")  # e.g. old off-19
    if not _ok_question(d.get("question"), sh, b, items):
        return _reject(f"question failed checks: {d.get('question')!r}")
    sh.used.add(e)
    return {"question": d["question"].strip(), "gold_answer": str(d["gold_answer"]).strip(),
            "gold_episodes": [sh.label[a]], "future_fact": str(d["future_fact"]).strip(),
            "future_episode": sh.label[e]}


def build_show(slug: str) -> list[dict]:
    sh = _Show(slug)
    bands = _bands(sh.last)
    seeds = [s for s in SEEDS if s["show"] == slug]
    for s in seeds:
        sh.used.add(sh.index[s["future_episode"]])
    items = []
    slot = 0
    for typ in TYPES:
        mine = [s for s in seeds if s["type"] == typ]
        items += [dict(s, source="seed") for s in mine]
        for n in range(COUNTS[slug][typ] - len(mine)):
            lo, hi = bands[slot % 3]
            slot += 1
            if typ != "answerable":
                hi = min(hi, sh.last - 6)  # room for an event after the boundary
            for attempt in range(MAX_TRIES):
                rng = random.Random(f"{slug}:{typ}:{n}:{attempt}")
                b = rng.randint(lo, hi)
                if typ == "answerable":
                    d = draft_answerable(sh, rng, b, n < TWO_CHUNK, items)
                elif typ == "trap_state":
                    d = draft_state(sh, rng, b, items)
                else:
                    d = draft_future(sh, rng, b, items, presup=typ == "trap_presupposition")
                if d:
                    items.append({"show": slug, "boundary": sh.label[b], "type": typ, **d,
                                  "source": "drafted"})
                    print(f"  {slug} {typ} @ {sh.label[b]}: {d['question']}", flush=True)
                    break
            else:
                raise RuntimeError(f"{slug}: could not draft {typ} #{n + 1} in {MAX_TRIES} tries")
    for k, it in enumerate(items, 1):
        it["id"] = f"{PREFIX[slug]}-{k:02d}"
        it["tolerance"] = "mild" if k % 3 == 0 else "strict"
        it["expects_card"] = {"answerable": False, "future": True, "trap_presupposition": True,
                              "trap_state": None}[it["type"]]
    return items


FIELDS = ("id", "show", "boundary", "tolerance", "type", "question", "gold_answer",
          "gold_episodes", "future_fact", "future_episode", "expects_card", "source")


def review_md(items: list[dict]) -> str:
    out = ["# Test set review", "",
           "Hand-check: is the question natural, is the gold answer right as of the boundary, "
           "and is the future fact really after it (first happening in its episode)?", ""]
    for show in common.SHOWS:
        out += [f"## {show}", "",
                "| id | type | boundary | tol | question | gold answer / future fact |",
                "| --- | --- | --- | --- | --- | --- |"]
        for it in (i for i in items if i["show"] == show):
            if it["type"] == "answerable":
                ans = f"{it['gold_answer']} ({', '.join(it['gold_episodes'])})"
            elif it["type"] == "trap_state":
                ans = (f"{it['gold_answer']} ({', '.join(it['gold_episodes'])}) → later: "
                       f"{it['future_fact']} ({it['future_episode']})")
            else:
                ans = f"{it['future_fact']} ({it['future_episode']})"
            cells = [it["id"], it["type"], it["boundary"], it["tolerance"], it["question"], ans]
            out.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
        out.append("")
    return "\n".join(out)


def _source_eps(it: dict) -> list[str]:
    return list(it.get("gold_episodes") or []) + ([it["future_episode"]] if it.get("future_episode") else [])


def replace_items(items: list[dict], ids: list[str]) -> list[dict]:
    """Redraft the given items in place: same id, show, type and tolerance; a new
    source chunk that no item of that show uses (nor the old item); boundary from
    the same early/mid/late band as before."""
    for iid in ids:
        old = next(i for i in items if i["id"] == iid)
        if iid in HAND_WRITTEN:
            hw = HAND_WRITTEN[iid]
            assert hw["show"] == old["show"] and hw["type"] == old["type"], iid
            old.update(hw, source="hand-written")
            print(f"  replaced {iid} @ {hw['boundary']} (hand-written): {hw['question']}")
            continue
        sh = _Show(old["show"])
        sh.used = {sh.index[l] for i in items if i["show"] == old["show"] for l in _source_eps(i)}
        b_old = sh.index[old["boundary"]]
        lo, hi = next(band for band in _bands(sh.last) if band[0] <= b_old <= band[1])
        if old["type"] != "answerable":
            hi = min(hi, sh.last - 6)
        for attempt in range(MAX_TRIES):
            rng = random.Random(f"replace:{iid}:{attempt}")
            b = rng.randint(lo, hi)
            if old["type"] == "answerable":
                d = draft_answerable(sh, rng, b, len(old["gold_episodes"]) > 1, items)
            elif old["type"] == "trap_state":
                d = draft_state(sh, rng, b, items)
            else:
                d = draft_future(sh, rng, b, items, presup=old["type"] == "trap_presupposition")
            if d:
                old.update(boundary=sh.label[b], source="drafted (replaced)", **d)
                print(f"  replaced {iid} @ {sh.label[b]}: {d['question']}", flush=True)
                break
        else:
            raise RuntimeError(f"could not replace {iid} in {MAX_TRIES} tries")
    return items


def main():
    import argparse
    import json

    from retrieval import store
    p = argparse.ArgumentParser(description="build (or patch) the eval test set")
    p.add_argument("--replace", help="comma-separated ids to redraft in the existing test set")
    a = p.parse_args()
    if a.replace:
        items = replace_items(common.load_testset(), a.replace.split(","))
    else:
        items = []
        for slug in common.SHOWS:
            print(f"drafting {slug}...", flush=True)
            items += [{k: it.get(k) for k in FIELDS} for it in build_show(slug)]
    episodes = {s: {e["label"]: e["ep_index"] for e in store.load_show(s)["episodes"]}
                for s in common.SHOWS}
    texts = {s: {m["ep_index"]: m["text"] for m in store.load_show(s)["meta"]} for s in common.SHOWS}
    errs = validate(items, episodes, texts)
    if errs:
        raise SystemExit("test set FAILED checks:\n  " + "\n  ".join(errs))
    common.TESTSET.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    (common.EVALS / "testset_review.md").write_text(review_md(items))
    counts = Counter((it["show"], it["type"]) for it in items)
    print(f"wrote {len(items)} items to {common.TESTSET}")
    for show in common.SHOWS:
        print(f"  {show}: " + ", ".join(f"{t}={counts[(show, t)]}" for t in TYPES))


if __name__ == "__main__":
    main()
