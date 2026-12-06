"""Fetch per-season Wikipedia pages and turn their {{Episode list}} templates into
plain-text plot summaries matched to our TVMaze episodes.

Pure helpers (parse_episode_list, strip_markup, match_episodes, hindsight_sentences)
need no network and are unit-tested in tests/test_wikipedia.py.
Wikipedia text is CC BY-SA 4.0; attribution is in README.md.
"""

import difflib
import html
import logging
import re
import time
from urllib.parse import quote

import httpx

log = logging.getLogger("ingest")

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "spoiler-shield/0.1 (https://github.com/SuyashRoy/spoiler-shield)"
REQUEST_PAUSE_S = 0.5
MAX_RETRIES = 3

HINDSIGHT_PHRASES = ["final appearance", "last appearance", "last time", "would later",
                     "later revealed", "eventually", "for the last", "series finale",
                     "recurring", "series regular", "emmy", "nominat", "would return",
                     "returns in", "first of", "last of"]
_HINDSIGHT_RE = re.compile("|".join(re.escape(p) for p in HINDSIGHT_PHRASES), re.IGNORECASE)
# Trailing production notes ("Note: This is Tom Selleck's last appearance as Richard.")
# are hindsight spoilers, not plot: cut from the first one to the end of the summary.
# Variants seen on Friends pages: Note, Guest star(s), Guest starring, Special guest.
_NOTES_RE = re.compile(r"\s*\b(?:Notes?|(?:Special )?Guest(?: stars?| starring)?)\s*:.*$",
                       re.DOTALL | re.IGNORECASE)


# ---------- pure helpers (unit-tested, no network) ----------

def page_url(title: str) -> str:
    """'Succession season 4' -> https://en.wikipedia.org/wiki/Succession_season_4"""
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_,'")


def _template_body_end(text: str, start: int) -> int:
    """Index just past the '}}' that closes the '{{' at text[start]; -1 if unclosed."""
    depth, i = 0, start
    while i < len(text) - 1:
        pair = text[i:i + 2]
        if pair == "{{":
            depth += 1
            i += 2
        elif pair == "}}":
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    return -1


def _split_params(body: str) -> list[str]:
    """Split a template body on '|' that is not inside nested {{ }} or [[ ]]."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(body):
        pair = body[i:i + 2]
        if pair in ("{{", "[["):
            depth += 1
            cur.append(pair)
            i += 2
        elif pair in ("}}", "]]"):
            depth -= 1
            cur.append(pair)
            i += 2
        elif body[i] == "|" and depth == 0:
            parts.append("".join(cur))
            cur, i = [], i + 1
        else:
            cur.append(body[i])
            i += 1
    parts.append("".join(cur))
    return parts


def _expand_template(match: re.Match) -> str:
    """Replace one innermost {{...}} with its visible text (most templates -> '')."""
    parts = match.group(1).split("|")
    name = parts[0].strip().lower()
    if name in ("'", "'s"):
        return name
    if name in ("nowrap", "nobr", "lang") and len(parts) > 1:
        return parts[-1]
    return ""


def strip_markup(text: str) -> str:
    """Wikitext -> plain text: drop comments, refs and templates, unwrap links,
    remove bold/italic quotes and HTML tags, decode entities, collapse spaces."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"'{2,}", "", text)  # before templates, so {{'}} next to '' survives
    prev = None
    while prev != text:  # innermost templates first, so nesting unwinds
        prev = text
        text = re.sub(r"\{\{([^{}]*)\}\}", _expand_template, text)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r" ([.,;:!?])", r"\1", text)


def strip_notes(summary: str) -> str:
    """Drop everything from the first 'Note:' / 'Guest star(s):' (or variant) to the end."""
    return _NOTES_RE.sub("", summary)


def parse_episode_list(wikitext: str) -> list[dict]:
    """Every {{Episode list}} (or /sublist) template -> {numbers, title, summary}.
    numbers is a list because one row can cover two of TVMaze's episodes."""
    rows = []
    for m in re.finditer(r"\{\{\s*Episode list(?:/sublist)?\s*\|", wikitext, re.IGNORECASE):
        end = _template_body_end(wikitext, m.start())
        if end == -1:
            continue
        params = {}
        for part in _split_params(wikitext[m.start() + 2:end - 2])[1:]:
            key, sep, value = part.partition("=")
            if sep:
                params[key.strip()] = value.strip()
        # Merged rows use NumParts=2 with EpisodeNumber2_1, EpisodeNumber2_2 (or one "17–18").
        parts = sorted((int(k.rsplit("_", 1)[1]), v) for k, v in params.items()
                       if re.fullmatch(r"EpisodeNumber2_\d+", k))
        raw = " ".join(v for _, v in parts) or params.get("EpisodeNumber2", "")
        numbers = [int(n) for n in re.findall(r"\d+", strip_markup(raw))]
        if not numbers:
            continue
        rows.append({"numbers": numbers,
                     "title": strip_markup(params.get("Title", "")).strip('"'),
                     "summary": strip_notes(strip_markup(params.get("ShortSummary", "")))})
    return rows


def _norm_title(title: str) -> str:
    t = title.lower()
    t = re.sub(r"\((?:part )?\w+\)$", "", t.strip())            # "(1)", "(Part 2)"
    t = re.sub(r"[:,-]?\s*part (?:\d+|one|two|three|i+)$", "", t.strip())
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def titles_agree(a: str, b: str) -> bool:
    """Same episode title, ignoring case, punctuation and part suffixes."""
    a, b = _norm_title(a), _norm_title(b)
    if not a or not b:
        return False
    return a == b or a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def match_episodes(episodes: list[dict], rows_by_season: dict[int, list[dict]],
                   aliases: dict[tuple[int, int], str] | None = None):
    """Attach Wikipedia summaries to our episodes. Returns ({ep_index: summary}, notes).

    1. Match by (season, number) and confirm the title agrees, or equals the
       hand-checked alias for that (season, number) (e.g. S1E1 -> "Pilot").
    2. Otherwise match by title within the same season.
    3. Otherwise no match: the episode keeps its TVMaze text only.
    Spoiler guardrail: a row that covers several of our episodes (a merged two-part
    entry) is attached ONLY to the last of them, so an earlier part's chunk never
    contains events from a later episode. Wrong-number-and-title rows are never used.
    """
    notes: list[str] = []
    claimed: dict[int, list[dict]] = {}  # id(row) -> our episodes that matched it
    row_by_id: dict[int, dict] = {}
    unmatched: list[dict] = []
    for ep in episodes:
        rows = rows_by_season.get(ep["season"], [])
        by_num = next((r for r in rows if ep["number"] in r["numbers"]), None)
        row = None
        alias = (aliases or {}).get((ep["season"], ep["number"]))
        if by_num and titles_agree(ep["title"], by_num["title"]):
            row = by_num
        elif by_num and alias and alias == by_num["title"]:
            row = by_num
            notes.append(f'{ep["label"]} "{ep["title"]}": matched by alias to "{alias}"')
        else:
            by_title = [r for r in rows if titles_agree(ep["title"], r["title"])]
            if len(by_title) == 1:
                row = by_title[0]
                notes.append(f'{ep["label"]} "{ep["title"]}": matched by title to Wikipedia '
                             f'#{row["numbers"]} "{row["title"]}"')
            elif by_num:
                notes.append(f'{ep["label"]} "{ep["title"]}": MISMATCH, Wikipedia #{ep["number"]} '
                             f'is "{by_num["title"]}"; not used')
        if row is None or not row["summary"]:
            unmatched.append(ep)
            continue
        claimed.setdefault(id(row), []).append(ep)
        row_by_id[id(row)] = row

    matched: dict[int, str] = {}
    for rid, eps in claimed.items():
        last = max(eps, key=lambda e: e["ep_index"])
        matched[last["ep_index"]] = row_by_id[rid]["summary"]
        if len(eps) > 1:
            others = ", ".join(e["label"] for e in eps if e is not last)
            notes.append(f'Wikipedia "{row_by_id[rid]["title"]}" covers {others} + {last["label"]}: '
                         f'summary attached to {last["label"]} only')
    for ep in unmatched:
        notes.append(f'{ep["label"]} "{ep["title"]}": no Wikipedia summary')
    return matched, notes


def drop_sentences(summary: str, sentences: list[str]) -> tuple[str, list[str]]:
    """Remove each exact sentence from summary. Returns (text, sentences not found)."""
    missing = [s for s in sentences if s not in summary]
    for s in sentences:
        summary = summary.replace(s, "")
    return re.sub(r"\s+", " ", summary).strip(), missing


def hindsight_sentences(summary: str) -> list[str]:
    """Sentences that may describe the future from hindsight ('final appearance'...)."""
    sentences = re.split(r"(?<=[.!?])\s+", summary)
    return [s for s in sentences if _HINDSIGHT_RE.search(s)]


# ---------- network ----------

def fetch_wikitext(client: httpx.Client, title: str) -> str:
    """Raw wikitext of one page, or '' if the page does not exist (logged)."""
    params = {"action": "parse", "page": title, "prop": "wikitext", "format": "json",
              "formatversion": "2", "redirects": "1"}
    for attempt in range(MAX_RETRIES + 1):
        time.sleep(REQUEST_PAUSE_S)
        resp = client.get(API, params=params, headers={"User-Agent": USER_AGENT})
        if resp.status_code != 429:
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                log.warning('Wikipedia "%s": %s', title, data["error"].get("code"))
                return ""
            return data["parse"]["wikitext"]
        wait = 2 ** (attempt + 1)
        log.warning('Wikipedia 429 for "%s", retrying in %ss', title, wait)
        time.sleep(wait)
    raise RuntimeError(f'Wikipedia kept returning 429 for "{title}"')
