import numpy as np
import pytest

from claimtrace import config
from claimtrace.evaluate import bootstrap_ci, compare_metrics, compare_tier, paired_bootstrap, rank_changes


def slices(mrr=0.9, hit=0.98, n=135, miss_n=0):
    full = {"n": n, "hit@1": 0.8, "hit@10": hit, "hit@30": 1.0, "mrr@10": mrr}
    return {"overall": full, "same_cpc": {**full, "n": n - 1}, "bm25_miss": {"n": miss_n}}


def failed(rows):
    return [(r["system"], r["slice"]) for r in rows if not r["ok"]]


def test_identical_results_pass():
    assert failed(compare_metrics({"bm25": slices()}, {"bm25": slices()})) == []


def test_difference_at_tolerance_passes_and_above_fails():
    assert failed(compare_metrics({"bm25": slices(mrr=0.9)}, {"bm25": slices(mrr=0.905)})) == []
    rows = compare_metrics({"bm25": slices(hit=0.98)}, {"bm25": slices(hit=0.9874)})
    assert failed(rows) == [("bm25", "overall"), ("bm25", "same_cpc")]


def test_n_must_match_exactly():
    rows = compare_metrics({"bm25": slices(miss_n=0)}, {"bm25": slices(miss_n=1)})
    assert failed(rows) == [("bm25", "bm25_miss")]


def test_empty_slice_is_compared_on_n_only():
    [row] = [r for r in compare_metrics({"bm25": slices()}, {"bm25": slices()}) if r["slice"] == "bm25_miss"]
    assert row["ok"] and row["mrr@10"] == (None, None)


def test_missing_or_extra_system_fails():
    rows = compare_metrics({"bm25": slices(), "dense": slices()}, {"bm25": slices(), "hybrid": slices()})
    assert {system for system, _ in failed(rows)} == {"dense", "hybrid"}


def test_rank_changes_counts_queries_not_metrics():
    stored = {"bm25": {"a": 1, "b": 2, "c": None}}
    new = {"bm25": [{"doc_number": "a", "rank": 2}, {"doc_number": "b", "rank": 1},
                    {"doc_number": "c", "rank": None}]}
    assert rank_changes(stored, new) == {"bm25": 2}


def test_unscored_target_ranks_below_every_scored_one():
    new = [{"doc_number": "a", "rank": 200}, {"doc_number": "b", "rank": None}]
    old = [{"doc_number": "a", "rank": None}, {"doc_number": "b", "rank": None}]
    c = paired_bootstrap(new, old, "rank", [0, 1])
    assert (c["wins"], c["losses"], c["ties"]) == (1, 0, 1)


@pytest.mark.parametrize("n, has_interval", [(config.MIN_CI_QUERIES - 1, False), (config.MIN_CI_QUERIES, True)])
def test_small_slices_get_no_interval(n, has_interval):
    runs = {system: [{"doc_number": str(i), "rank": 1 + i % 3} for i in range(n)] for system in config.EVAL_SYSTEMS}
    comparisons = compare_tier(runs, list(range(n)))
    assert [(c["system"], c["baseline"]) for c in comparisons] == config.TIER_COMPARISONS
    assert all((c["ci95"] is not None) == has_interval and c["n"] == n for c in comparisons)


def test_bootstrap_without_groups_matches_resampling_each_value():
    values = np.random.default_rng(0).normal(size=37)
    draws = np.random.default_rng(config.SEED).integers(0, 37, (config.BOOTSTRAP_RESAMPLES, 37))
    assert bootstrap_ci(values) == tuple(np.percentile(values[draws].mean(axis=1), [2.5, 97.5]))


def test_bootstrap_with_groups_resamples_whole_groups():
    values = np.array([1.0] * 10 + [0.0] * 10)
    groups = np.array(["a"] * 10 + ["b"] * 10)
    assert bootstrap_ci(values, groups) == (0.0, 1.0)  # two groups: a resample is all a, all b, or both
    low, high = bootstrap_ci(values)
    assert 0.0 < low < 0.5 < high < 1.0
