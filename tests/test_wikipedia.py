"""Unit tests for ingest/wikipedia.py: wikitext parsing, markup stripping and
episode matching (incl. two-part episodes). No network."""

from ingest.ingest_show import chunk_text
from ingest.wikipedia import (
    drop_sentences,
    hindsight_sentences,
    match_episodes,
    page_url,
    parse_episode_list,
    strip_markup,
    strip_notes,
)

WIKITEXT = """
{{Episode table |background=#1F4E79 |overall=5 |season=5 |title=22 |episodes=
{{Episode list/sublist|Succession (season 4)
 |EpisodeNumber   = 31
 |EpisodeNumber2  = 1
 |Title           = The Munsters
 |RTitle          = <ref>{{cite web|url=http://x|title=Ratings}}</ref>
 |ShortSummary    = [[Logan Roy|Logan]] holds a party.{{efn|Filmed in 2022.}} The siblings
 bid for ''Pierce''{{'}}s network.<ref name="a">Source</ref> Tom&nbsp;worries.<!-- note -->
 |LineColor       = 1F4E79
}}
{{Episode list/sublist|Succession (season 4)
 |EpisodeNumber   = 40
 |EpisodeNumber2  = 10
 |Title           = "With Open Eyes"
 |ShortSummary    = The board votes. See [https://example.com the vote].
}}
}}
"""


def test_parse_episode_list_reads_fields_and_strips_markup():
    rows = parse_episode_list(WIKITEXT)
    assert [r["numbers"] for r in rows] == [[1], [10]]
    assert rows[0]["title"] == "The Munsters"
    assert rows[1]["title"] == "With Open Eyes"
    assert rows[0]["summary"] == ("Logan holds a party. The siblings bid for Pierce's network. "
                                  "Tom worries.")
    assert rows[1]["summary"] == "The board votes. See the vote."


def test_merged_episode_numbers_parse_to_lists():
    for value in ("17–18", "17<br />18", "17<br/>18"):
        text = f"{{{{Episode list|EpisodeNumber2 = {value}|Title = The Last One|ShortSummary = x}}}}"
        assert parse_episode_list(text)[0]["numbers"] == [17, 18]
    # The form Friends S10 and Office S4 actually use:
    text = ("{{Episode list/sublist|Friends season 10\n|NumParts= 2\n|EpisodeNumber_1=235\n"
            "|EpisodeNumber_2=236\n|EpisodeNumber2_1=17\n|EpisodeNumber2_2=18\n"
            "|Title=[[The Last One (Friends)|The Last One]] \n|ShortSummary=x\n}}")
    row = parse_episode_list(text)[0]
    assert (row["numbers"], row["title"]) == ([17, 18], "The Last One")


def test_strip_markup_nested_templates_and_links():
    assert strip_markup("A{{efn|note {{small|x}} y}}B [[Main|shown]] [[Plain]]") == "AB shown Plain"
    assert strip_markup("{{nowrap|Kendall Roy}}") == "Kendall Roy"


def ep(ep_index, season, number, title):
    return {"ep_index": ep_index, "season": season, "number": number,
            "label": f"S{season}E{number}", "title": title}


def test_match_by_season_and_number():
    episodes = [ep(1, 1, 1, "Pilot"), ep(2, 1, 2, "Diversity Day")]
    rows = {1: [{"numbers": [1], "title": "Pilot", "summary": "p"},
                {"numbers": [2], "title": "Diversity Day", "summary": "d"}]}
    matched, notes = match_episodes(episodes, rows)
    assert matched == {1: "p", 2: "d"}
    assert notes == []


def test_merged_two_part_row_attaches_only_to_last_part():
    """GUARDRAIL: the merged summary describes Part 2 too, so Part 1's chunk must
    not carry it; a user who has only watched Part 1 would see Part 2 events."""
    episodes = [ep(16, 10, 16, "The One with Rachel's Going Away Party"),
                ep(17, 10, 17, "The Last One (1)"), ep(18, 10, 18, "The Last One (2)")]
    rows = {10: [{"numbers": [16], "title": "The One with Rachel's Going Away Party", "summary": "r"},
                 {"numbers": [17, 18], "title": "The Last One", "summary": "finale"}]}
    matched, notes = match_episodes(episodes, rows)
    assert matched == {16: "r", 18: "finale"}
    assert any("attached to S10E18 only" in n for n in notes)


def test_tvmaze_split_matched_by_title_when_wikipedia_numbers_shift():
    """Wikipedia lists 'Niagara' as one #4 row, so its #5 is the next episode;
    TVMaze splits Niagara into E4/E5. E5 must match by title, not number."""
    episodes = [ep(4, 6, 4, "Niagara (1)"), ep(5, 6, 5, "Niagara (2)"), ep(6, 6, 6, "Mafia")]
    rows = {6: [{"numbers": [4], "title": "Niagara", "summary": "n"},
                {"numbers": [5], "title": "Mafia", "summary": "m"}]}
    matched, notes = match_episodes(episodes, rows)
    assert matched == {5: "n", 6: "m"}  # Niagara on Part 2 only; Mafia found by title
    assert any("S6E6" in n and "matched by title" in n for n in notes)
    assert any("attached to S6E5 only" in n for n in notes)


def test_wrong_title_on_number_match_is_not_used():
    episodes = [ep(9, 4, 9, "Church and State")]
    rows = {4: [{"numbers": [9], "title": "With Open Eyes", "summary": "spoiler"}]}
    matched, notes = match_episodes(episodes, rows)
    assert matched == {}
    assert any("MISMATCH" in n for n in notes)


def test_chunk_text_with_and_without_wikipedia():
    e = {"season": 4, "number": 10, "title": "With Open Eyes", "summary": "Teaser."}
    assert chunk_text("Succession", e) == 'Succession S4E10 "With Open Eyes": Teaser.'
    assert chunk_text("Succession", e | {"wiki_summary": "Plot."}) == (
        'Succession S4E10 "With Open Eyes": Teaser.\nPlot.')
    assert chunk_text("Succession", e | {"summary": "", "wiki_summary": "Plot."}) == (
        'Succession S4E10 "With Open Eyes"\nPlot.')


def test_hindsight_scan_and_page_url():
    s = "Holly arrives. This is Michael's final appearance. It would later matter."
    assert hindsight_sentences(s) == ["This is Michael's final appearance.", "It would later matter."]
    assert page_url("Succession season 4") == "https://en.wikipedia.org/wiki/Succession_season_4"
    assert page_url("The Office (American TV series) season 4") == (
        "https://en.wikipedia.org/wiki/The_Office_(American_TV_series)_season_4")


def test_strip_notes_cuts_hindsight_production_notes():
    # Real Friends text (S1E2, S6E25, S9E22): plot is kept, notes are dropped.
    s1e2 = ("Ross's ex-wife Carol announces she is pregnant. Note: This is Anita Barone's only "
            "appearance as Carol. Jane Sibbett appears as Carol in all following appearances.")
    assert strip_notes(s1e2) == "Ross's ex-wife Carol announces she is pregnant."
    s6e25 = ("Richard tells Monica he wants to marry her. "
             "Note: This is Tom Selleck's last appearance as Richard.")
    assert strip_notes(s6e25) == "Richard tells Monica he wants to marry her."
    assert strip_notes("Ross dates. Guest stars: Hank Azaria as David") == "Ross dates."
    assert strip_notes("Ross dates. Guest star: Isabella Rossellini.") == "Ross dates."
    for label in ("Guest Starring", "Guest starring", "Guest Stars", "Special Guest", "Special guest"):
        assert strip_notes(f"Ross dates. {label}: Elliott Gould as Jack Geller.") == "Ross dates."
    assert strip_notes("No notes here.") == "No notes here."


def test_notes_are_stripped_during_parsing():
    text = ("{{Episode list|EpisodeNumber2=25|Title=The One with the Proposal|ShortSummary="
            "Chandler proposes.<br /><br />'''Note:''' This is [[Tom Selleck]]'s "
            "last appearance.}}")
    assert parse_episode_list(text)[0]["summary"] == "Chandler proposes."


def test_alias_allows_only_the_exact_hand_checked_pair():
    episodes = [ep(1, 1, 1, "The One Where Monica Gets a Roommate")]
    rows = {1: [{"numbers": [1], "title": "Pilot", "summary": "p"}]}
    assert match_episodes(episodes, rows)[0] == {}
    matched, notes = match_episodes(episodes, rows, {(1, 1): "Pilot"})
    assert matched == {1: "p"} and any("alias" in n for n in notes)
    assert match_episodes(episodes, rows, {(1, 1): "Pilot (alt)"})[0] == {}


def test_drop_sentences_removes_exact_sentence_and_reports_missing():
    s2e15 = ("Monica dates Richard. The episode introduces Tom Selleck in a recurring guest role "
             "that led to an Emmy Award nomination. Ross buys a monkey suit.")
    bad = ("The episode introduces Tom Selleck in a recurring guest role that led to an "
           "Emmy Award nomination.")
    text, missing = drop_sentences(s2e15, [bad, "Not in the text."])
    assert text == "Monica dates Richard. Ross buys a monkey suit."
    assert missing == ["Not in the text."]


def test_hindsight_scan_new_phrases():
    s = "Richard is a recurring love interest. Ross buys a suit. It got an Emmy nomination."
    assert hindsight_sentences(s) == ["Richard is a recurring love interest.",
                                      "It got an Emmy nomination."]
