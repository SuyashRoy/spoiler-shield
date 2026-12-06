"""Ingest TVMaze episodes into Firestore: one embedded chunk per episode (TVMaze
teaser + Wikipedia plot summary) plus a first-appearance map of named characters.

Usage: python -m ingest.ingest_show --show office [--dry-run]   |   --all
--dry-run fetches and matches only: prints coverage and hindsight sentences,
no embedding, no Firestore writes.

app.config, memory.db and the NIM clients are imported inside the functions that
use them, so the pure helpers (and tests/test_ingest.py) need no .env or network.
"""

import argparse
import html
import json
import logging
import re
import time

import httpx

from ingest import wikipedia

log = logging.getLogger("ingest")

TVMAZE_EPISODES = "https://api.tvmaze.com/shows/{id}/episodes"  # specials excluded by default
REQUEST_PAUSE_S = 0.5
MAX_RETRIES = 3
EMBED_BATCH = 32
WRITE_BATCH = 20  # each chunk has 2048 floats, each indexed: 400 hit the 10 MiB limit, 100 timed out
ENTITY_BATCH = 10

ENTITY_PROMPT = """Below are TV episode summaries, each tagged with its episode label.
For each label, list the named characters that appear IN THAT SUMMARY'S TEXT.
Use the full canonical name when the summary makes it clear (e.g. "Pam" -> "Pam Beesly").
Do NOT use outside knowledge of the show: if a name is not in the summary, leave it out.
Return ONLY JSON shaped like {{"S1E1": ["Full Name", ...], "S1E2": []}} with every label as a key.

{summaries}"""


# ---------- pure helpers (unit-tested, no network) ----------

def clean_summary(raw: str | None) -> str:
    """Strip HTML tags and entities from a TVMaze summary and collapse whitespace."""
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r" ([.,;:!?])", r"\1", text)  # "kiss ." from "<b>kiss</b>." -> "kiss."


def index_episodes(raw_episodes: list[dict]) -> list[dict]:
    """Sort by (season, number) and number EVERY episode from 1, including ones
    with empty summaries, so ep_index always matches true episode order."""
    ordered = sorted(raw_episodes, key=lambda e: (e["season"], e["number"]))
    episodes = []
    for i, e in enumerate(ordered, start=1):
        episodes.append({
            "ep_index": i,
            "season": e["season"],
            "number": e["number"],
            "label": f"S{e['season']}E{e['number']}",
            "title": e.get("name") or "",
            "summary": clean_summary(e.get("summary")),
            "source_url": e.get("url") or "",
        })
    return episodes


def chunk_text(show_name: str, ep: dict) -> str:
    """The text that gets embedded and later shown to the LLM for one episode:
    the TVMaze line, then the Wikipedia plot summary on its own line if there is one."""
    line = f'{show_name} S{ep["season"]}E{ep["number"]} "{ep["title"]}"'
    if ep["summary"]:
        line += f': {ep["summary"]}'
    wiki = ep.get("wiki_summary")
    return f"{line}\n{wiki}" if wiki else line


def episode_list(episodes: list[dict]) -> list[dict]:
    """Full label list for shows/{slug}, including episodes that have no chunk."""
    return [{"label": e["label"], "ep_index": e["ep_index"], "title": e["title"]} for e in episodes]


def parse_entities(text: str, valid_labels: set[str]) -> dict[str, list[str]] | None:
    """Pull the first JSON object out of an LLM reply. Keeps only labels from this
    batch and string names. Returns None if nothing parseable was found."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    out = {}
    for label, names in data.items():
        if label in valid_labels and isinstance(names, list):
            out[label] = [n.strip() for n in names if isinstance(n, str) and n.strip()]
    return out


def first_seen(per_episode: dict[str, list[str]], label_to_index: dict[str, int]) -> dict[str, int]:
    """Collapse {label: [names]} into {name: earliest ep_index the name appears in}."""
    seen: dict[str, int] = {}
    for label, names in per_episode.items():
        idx = label_to_index[label]
        for name in names:
            if name not in seen or idx < seen[name]:
                seen[name] = idx
    return seen


# ---------- network / Firestore steps ----------

def fetch_episodes(client: httpx.Client, tvmaze_id: int) -> list[dict]:
    """GET all regular episodes of a show, backing off on HTTP 429 (max 3 retries)."""
    url = TVMAZE_EPISODES.format(id=tvmaze_id)
    for attempt in range(MAX_RETRIES + 1):
        time.sleep(REQUEST_PAUSE_S)
        resp = client.get(url)
        if resp.status_code != 429:
            resp.raise_for_status()
            return resp.json()
        wait = 2 ** (attempt + 1)
        log.warning("TVMaze 429 for show %s, retrying in %ss", tvmaze_id, wait)
        time.sleep(wait)
    raise RuntimeError(f"TVMaze kept returning 429 for show {tvmaze_id}")


def embed_chunks(texts: list[str]) -> list[list[float]]:
    """Embed chunk texts as documents (queries use embed_query) in batches of 32."""
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

    from app import config

    kwargs = {"model": config.NIM_EMBED_MODEL, "api_key": config.NVIDIA_API_KEY}
    if config.NIM_BASE_URL:
        kwargs["base_url"] = config.NIM_BASE_URL
    embedder = NVIDIAEmbeddings(**kwargs)
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        vectors.extend(embedder.embed_documents(texts[i:i + EMBED_BATCH]))
    return vectors


def extract_entities(chunked: list[dict]) -> dict[str, list[str]]:
    """Ask the chat model for named characters, 10 summaries per call.
    A bad batch is retried once, then skipped and logged."""
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    from app import config

    def make(model):
        # Nemotron 3.5 reasons by default and spent the whole token budget
        # thinking (content == "", finish_reason == "length"). Extraction needs
        # no reasoning, so turn it off: ~3 s per batch instead of a timeout.
        kwargs = {"model": model, "api_key": config.NVIDIA_API_KEY, "temperature": 0,
                  "max_completion_tokens": 2048,
                  "model_kwargs": {"chat_template_kwargs": {"enable_thinking": False}}}
        if config.NIM_BASE_URL:
            kwargs["base_url"] = config.NIM_BASE_URL
        return ChatNVIDIA(**kwargs)

    llm = make(config.NIM_CHAT_MODEL)
    if config.NIM_CHAT_MODEL_BACKUP:
        llm = llm.with_fallbacks([make(config.NIM_CHAT_MODEL_BACKUP)])

    per_episode: dict[str, list[str]] = {}
    for i in range(0, len(chunked), ENTITY_BATCH):
        batch = chunked[i:i + ENTITY_BATCH]
        labels = {e["label"] for e in batch}
        summaries = "\n\n".join(f'{e["label"]}: {e["text"]}' for e in batch)
        prompt = ENTITY_PROMPT.format(summaries=summaries)
        parsed = None
        for attempt in range(2):
            try:
                parsed = parse_entities(llm.invoke(prompt).content, labels)
            except Exception as exc:  # network/model error counts as a bad batch
                log.warning("entity call failed (%s): %s", attempt + 1, exc)
            if parsed is not None:
                break
        if parsed is None:
            log.warning("entity batch %s..%s skipped: no valid JSON after retry",
                        batch[0]["label"], batch[-1]["label"])
            continue
        per_episode.update(parsed)
    return per_episode


def add_wikipedia(client: httpx.Client, show: dict, episodes: list[dict]) -> list[str]:
    """Fetch each season page, attach wiki_summary/wiki_url to matched episodes
    in place, and return the match notes (mismatches, merged parts, unmatched)."""
    rows_by_season, urls = {}, {}
    for season in sorted({e["season"] for e in episodes}):
        title = show["wiki_season"].format(n=season)
        rows_by_season[season] = wikipedia.parse_episode_list(wikipedia.fetch_wikitext(client, title))
        urls[season] = wikipedia.page_url(title)
    matched, notes = wikipedia.match_episodes(episodes, rows_by_season, show.get("wiki_aliases"))
    drops = show.get("wiki_drop", {})
    for e in episodes:
        if e["ep_index"] in matched:
            text = matched[e["ep_index"]]
            if (e["season"], e["number"]) in drops:
                text, missing = wikipedia.drop_sentences(text, drops[(e["season"], e["number"])])
                notes.append(f'{e["label"]}: dropped {len(drops[(e["season"], e["number"])]) - len(missing)} '
                             f'hand-reviewed sentence(s)')
                notes.extend(f'{e["label"]}: DROP NOT FOUND (Wikipedia changed?): "{s[:60]}..."'
                             for s in missing)
            e["wiki_summary"] = text
            e["wiki_url"] = urls[e["season"]]
    return notes


def print_coverage(slug: str, show_name: str, episodes: list[dict], notes: list[str]) -> None:
    """Matched count, average chunk length before/after, notes, hindsight sentences."""
    before = [len(chunk_text(show_name, {**e, "wiki_summary": None})) for e in episodes if e["summary"]]
    after = [len(chunk_text(show_name, e)) for e in episodes if e["summary"] or e.get("wiki_summary")]
    matched = [e for e in episodes if e.get("wiki_summary")]
    print(f"{slug}: Wikipedia matched {len(matched)}/{len(episodes)} episodes; "
          f"chunks {len(before)} -> {len(after)}; avg chunk chars {sum(before) // max(len(before), 1)} "
          f"-> {sum(after) // max(len(after), 1)}; longest {max(after, default=0)}")
    for n in notes:
        print(f"  note: {n}")
    hits = [(e["label"], s) for e in matched for s in wikipedia.hindsight_sentences(e["wiki_summary"])]
    print(f"  hindsight sentences to review: {len(hits)}")
    for label, sentence in hits:
        print(f"    [{label}] {sentence}")


def ingest_show(slug: str, dry_run: bool = False) -> dict | None:
    """Fetch, chunk, embed and write one show. Returns the summary counts
    (None for a dry run, which only prints coverage)."""
    from google.cloud import firestore

    from app import config
    from memory.db import get_db

    start = time.time()
    show = config.SHOWS[slug]
    with httpx.Client(timeout=30) as client:
        episodes = index_episodes(fetch_episodes(client, show["tvmaze_id"]))
        notes = add_wikipedia(client, show, episodes)
    print_coverage(slug, show["name"], episodes, notes)
    if dry_run:
        return None

    chunked = [e for e in episodes if e["summary"] or e.get("wiki_summary")]
    empty = [e for e in episodes if not (e["summary"] or e.get("wiki_summary"))]
    for e in empty:
        log.info('%s %s "%s": no TVMaze or Wikipedia summary, skipped', slug, e["label"], e["title"])

    texts = [chunk_text(show["name"], e) for e in chunked]
    for e, text in zip(chunked, texts):
        e["text"] = text  # the entity pass reads the same text that gets embedded
    vectors = embed_chunks(texts) if texts else []
    dims = {len(v) for v in vectors}
    if len(dims) > 1:
        raise RuntimeError(f"{slug}: embedding lengths differ: {sorted(dims)}")
    embed_dims = dims.pop() if dims else 0

    db = get_db()

    def chunk_ref(ep):
        # Fixed doc ID per episode: re-running overwrites, never duplicates.
        return db.collection("chunks").document(f"{slug}_{ep['ep_index']:04d}")

    writes = []  # (ref, data) to set, or (ref, None) to delete
    for ep, text, vec in zip(chunked, texts, vectors):
        writes.append((chunk_ref(ep), {
            "show_id": slug,
            "ep_index": ep["ep_index"],
            "season": ep["season"],
            "number": ep["number"],
            "label": ep["label"],
            "title": ep["title"],
            "text": text,
            "embedding": [float(x) for x in vec],
            "source_url": ep["source_url"],  # TVMaze episode page (primary citation)
            "sources": [ep["source_url"]] + ([ep["wiki_url"]] if ep.get("wiki_summary") else []),
        }))
    # Stale-chunk cleanup: an episode with no text from either source must not keep an old chunk.
    writes.extend((chunk_ref(ep), None) for ep in empty)

    for i in range(0, len(writes), WRITE_BATCH):
        batch = db.batch()
        for ref, data in writes[i:i + WRITE_BATCH]:
            if data is None:
                batch.delete(ref)
            else:
                batch.set(ref, data)
        batch.commit()

    # Written after every chunk batch, so an existing shows/{slug} means complete chunks.
    db.collection("shows").document(slug).set({
        "name": show["name"],
        "tvmaze_id": show["tvmaze_id"],
        "total_episodes": len(episodes),
        "episodes": episode_list(episodes),
        "embed_model": config.NIM_EMBED_MODEL,
        "embed_dims": embed_dims,
        "ingested_at": firestore.SERVER_TIMESTAMP,
    })

    label_to_index = {e["label"]: e["ep_index"] for e in episodes}
    entities = first_seen(extract_entities(chunked), label_to_index)
    db.collection("show_entities").document(slug).set({"entities": entities})

    return {
        "show": slug,
        "episodes_fetched": len(episodes),
        "chunks_written": len(chunked),
        "empty_skipped": len(empty),
        "embed_dims": embed_dims,
        "entities_found": len(entities),
        "seconds": round(time.time() - start, 1),
    }


def main() -> None:
    from app import config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--show", choices=sorted(config.SHOWS))
    group.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="fetch and match only; print coverage, write nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Keep our log lines readable: silence per-request INFO logs from httpx.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    slugs = list(config.SHOWS) if args.all else [args.show]
    for slug in slugs:
        s = ingest_show(slug, dry_run=args.dry_run)
        if s is None:
            continue
        print(f"{s['show']}: {s['episodes_fetched']} episodes fetched, "
              f"{s['chunks_written']} chunks written, {s['empty_skipped']} empty summaries skipped, "
              f"{s['entities_found']} entities found, dims={s['embed_dims']}, {s['seconds']}s")


if __name__ == "__main__":
    main()
