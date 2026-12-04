"""Unit tests for ingest's pure helpers: no network, no Firestore, no .env."""

from ingest.ingest_show import (
    chunk_text,
    clean_summary,
    episode_list,
    first_seen,
    index_episodes,
    parse_entities,
)


def raw(season, number, summary, name="T"):
    return {"season": season, "number": number, "name": name, "summary": summary,
            "url": f"https://www.tvmaze.com/episodes/{season}{number}"}


def test_clean_summary_strips_html_and_entities():
    assert clean_summary("<p>Ross &amp; Rachel <b>kiss</b>.</p>\n") == "Ross & Rachel kiss."
    assert clean_summary(None) == ""
    assert clean_summary("<p></p>") == ""


def test_index_sorts_and_numbers_across_seasons():
    eps = index_episodes([raw(2, 1, "c"), raw(1, 2, "b"), raw(1, 1, "a")])
    assert [(e["label"], e["ep_index"]) for e in eps] == [("S1E1", 1), ("S1E2", 2), ("S2E1", 3)]


def test_empty_summary_keeps_its_ep_index_and_label():
    """An episode with no summary gets no chunk but keeps its place in the
    order, so episodes after it keep the right ep_index and progress labels
    like "S1E2" still resolve (needed by label_to_index in Run 3)."""
    eps = index_episodes([raw(1, 1, "<p>a</p>"), raw(1, 2, ""), raw(1, 3, None), raw(2, 1, "d")])
    assert [e["ep_index"] for e in eps] == [1, 2, 3, 4]
    assert [e["summary"] for e in eps] == ["a", "", "", "d"]

    full = episode_list(eps)
    assert [e["label"] for e in full] == ["S1E1", "S1E2", "S1E3", "S2E1"]
    assert {e["label"]: e["ep_index"] for e in full}["S2E1"] == 4
    assert set(full[0]) == {"label", "ep_index", "title"}


def test_chunk_text_format():
    ep = index_episodes([raw(2, 3, "<p>Greg arrives.</p>", name="Pilot")])[0]
    assert chunk_text("Succession", ep) == 'Succession S2E3 "Pilot": Greg arrives.'


def test_parse_entities_handles_noise_and_bad_output():
    reply = 'Sure!\n```json\n{"S1E1": ["Greg Hirsch", 5, ""], "S9E9": ["Ghost"]}\n```'
    assert parse_entities(reply, {"S1E1", "S1E2"}) == {"S1E1": ["Greg Hirsch"]}
    assert parse_entities("no json here", {"S1E1"}) is None
    assert parse_entities("{not: valid}", {"S1E1"}) is None
    assert parse_entities("[1, 2]", {"S1E1"}) is None


def test_first_seen_keeps_earliest_episode():
    per_ep = {"S1E2": ["Kendall Roy"], "S1E1": ["Logan Roy"], "S3E1": ["Logan Roy", "Lukas Matsson"]}
    idx = {"S1E1": 1, "S1E2": 2, "S3E1": 21}
    assert first_seen(per_ep, idx) == {"Logan Roy": 1, "Kendall Roy": 2, "Lukas Matsson": 21}
