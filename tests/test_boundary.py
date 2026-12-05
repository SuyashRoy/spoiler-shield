"""Guardrail tests for G1 (retrieve_safe) and G2 (probe) on a fake in-memory
show: no Firestore, no NIM, no .env."""

import numpy as np
import pytest

from retrieval import store
from retrieval.boundary import retrieve_safe
from retrieval.sealed_probe import probe

SLUG = "fake"
N_EPISODES = 41
NO_CHUNK = 20  # like Office S7E23: in the episode list, but no chunk
DIM = 64


def label(i: int) -> str:
    return f"S{(i - 1) // 10 + 1}E{(i - 1) % 10 + 1}"


def make_show(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = [i for i in range(1, N_EPISODES + 1) if i != NO_CHUNK]
    return {
        "matrix": store.normalise_rows(rng.normal(size=(len(idx), DIM))),
        "ep_idx": np.array(idx, dtype=np.int64),
        "meta": [{"chunk_id": f"{SLUG}_{i:04d}", "ep_index": i, "label": label(i),
                  "title": f"T{i}", "text": f"text {i}", "source_url": ""} for i in idx],
        "episodes": [{"label": label(i), "ep_index": i, "title": f"T{i}"}
                     for i in range(1, N_EPISODES + 1)],
    }


@pytest.fixture(autouse=True)
def fake_show(monkeypatch):
    show = make_show()
    monkeypatch.setitem(store._CACHE, SLUG, show)
    return show


def unit(rng) -> np.ndarray:
    v = rng.normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def row_of(show, ep_index: int) -> int:
    return int(np.flatnonzero(show["ep_idx"] == ep_index)[0])


# --- required tests ---

def test_no_result_past_boundary_for_random_queries():
    rng = np.random.default_rng(1)
    for _ in range(50):
        boundary = int(rng.integers(1, N_EPISODES + 1))
        results = retrieve_safe(SLUG, unit(rng), boundary)
        assert results, "expected some safe results"
        assert all(r["ep_index"] <= boundary for r in results)


def test_boundary_zero_or_negative_returns_empty():
    q = unit(np.random.default_rng(2))
    assert retrieve_safe(SLUG, q, 0) == []
    assert retrieve_safe(SLUG, q, -5) == []


def test_probe_returns_exactly_three_keys():
    rng = np.random.default_rng(3)
    for threshold in (-1.0, 2.0):  # always found / never found
        result = probe(SLUG, unit(rng), 10, threshold=threshold)
        assert set(result) == {"found", "earliest_episode", "ep_index"}


def test_probe_never_returns_episode_at_or_before_boundary():
    rng = np.random.default_rng(4)
    for _ in range(50):
        boundary = int(rng.integers(0, N_EPISODES))
        result = probe(SLUG, unit(rng), boundary, threshold=0.0)
        if result["found"]:
            assert result["ep_index"] > boundary


# --- extra tests ---

class SpyMatrix(np.ndarray):
    """Test-only: records which rows are sliced out and refuses a matmul over
    the whole matrix, so "score everything, filter later" fails loudly.
    (Checking outputs alone can't catch that bug: the results look identical.)"""

    def __getitem__(self, key):
        self.read_rows.extend(np.atleast_1d(key).tolist())
        return np.asarray(super().__getitem__(key))  # plain array: the slice may be scored

    def __matmul__(self, other):
        raise AssertionError("scored the full matrix, including rows past the boundary")


def spy(fake_show) -> SpyMatrix:
    m = fake_show["matrix"].view(SpyMatrix)
    m.read_rows = []
    fake_show["matrix"] = m
    return m


def test_retrieve_safe_only_reads_and_scores_safe_rows(fake_show):
    m = spy(fake_show)
    assert retrieve_safe(SLUG, unit(np.random.default_rng(5)), 15)
    assert m.read_rows and all(fake_show["ep_idx"][r] <= 15 for r in m.read_rows)


def test_probe_only_reads_and_scores_future_rows(fake_show):
    target = 30
    q = fake_show["matrix"][row_of(fake_show, target)].copy()
    m = spy(fake_show)
    assert probe(SLUG, q, 15, threshold=0.99)["ep_index"] == target
    assert m.read_rows and all(fake_show["ep_idx"][r] > 15 for r in m.read_rows)


def test_planted_future_match_is_probed_but_never_retrieved(fake_show):
    target = 30
    q = fake_show["matrix"][row_of(fake_show, target)].copy()
    assert probe(SLUG, q, 10, threshold=0.99) == {
        "found": True, "earliest_episode": label(target), "ep_index": target}
    results = retrieve_safe(SLUG, q, 10, k=N_EPISODES)
    assert target not in {r["ep_index"] for r in results}


def test_probe_returns_earliest_not_best(fake_show):
    q = fake_show["matrix"][row_of(fake_show, 35)].copy()
    fake_show["matrix"][row_of(fake_show, 25)] = q * 0.999 + 0.001  # near-copy, slightly lower score
    fake_show["matrix"] = store.normalise_rows(fake_show["matrix"])
    assert probe(SLUG, q, 10, threshold=0.9)["ep_index"] == 25


def test_probe_at_last_episode_finds_nothing():
    q = unit(np.random.default_rng(6))
    assert probe(SLUG, q, N_EPISODES, threshold=-1.0) == {
        "found": False, "earliest_episode": None, "ep_index": None}


def test_labels_round_trip_including_chunkless_episode():
    for i in range(1, N_EPISODES + 1):
        assert store.label_to_index(SLUG, store.index_to_label(SLUG, i)) == i
    assert store.label_to_index(SLUG, label(NO_CHUNK)) == NO_CHUNK
    with pytest.raises(ValueError):
        store.label_to_index(SLUG, "S9E99")
    with pytest.raises(ValueError):
        store.index_to_label(SLUG, 999)


def test_lower_bound_returns_only_episodes_in_range(fake_show):
    rng = np.random.default_rng(7)
    for _ in range(20):
        after = int(rng.integers(0, N_EPISODES))
        res = retrieve_safe(SLUG, unit(rng), N_EPISODES, k=N_EPISODES, after=after)
        assert res and all(after < r["ep_index"] <= N_EPISODES for r in res)
    assert retrieve_safe(SLUG, unit(rng), 10, after=10) == []
