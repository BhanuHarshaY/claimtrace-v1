from claimtrace.evaluate import compare_metrics, rank_changes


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
