from datetime import date

import bm25s
import pytest
from fakes import FakeEncoder

from claimtrace import config, manifest, t1
from claimtrace.data import Patent, parse_claims
from claimtrace.index import Index, build_passages, encode, tokenize

QUERY = {"doc_number": "t", "text": "groove depth tread"}


def patent(doc: str, paragraphs: list[str]) -> Patent:
    return Patent(doc, "TIRE", "tread groove", paragraphs, parse_claims(["1 . A tire."]), "B60C1100FI",
                  date(2024, 3, 7))


@pytest.fixture
def index():
    """Target "t": paragraph shares with QUERY are 1/3, 1, 1/3, 1/3 and 0."""
    patents = [patent("t", ["rubber tread", "groove depth tread", "tread wear", "bead tread", "rim"]),
               patent("o", ["hub spoke rim", "spoke tread"]),
               patent("few", ["groove", "depth", "tread"])]
    texts = build_passages(patents)[3]
    bm25 = bm25s.BM25()
    bm25.index(tokenize(texts, "en"), show_progress=False)
    index = Index(patents, encode(FakeEncoder(), texts), bm25, {"source": "hub", "id": "not-a-model"}, lang="en")
    index._encoder = FakeEncoder()
    return index


def test_mask_takes_abstract_and_top_paragraphs_with_ties_to_the_earlier_one(index):
    m = t1.mask(index, QUERY)
    # Paragraphs 1, 3 and 4 tie at 1/3; the two earlier ones fill the last places.
    assert m["refs"] == ["abstract", "para 1", "para 2", "para 3"]
    assert m["best_after"] == pytest.approx(1 / 3)


def test_target_with_too_few_paragraphs_is_left_out(index):
    assert t1.mask(index, {"doc_number": "few", "text": "groove"}) is None


def test_quartiles_put_boundary_ties_in_the_lower_quartile():
    bounds, labels = t1.quartiles([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    assert list(bounds) == pytest.approx([0.275, 0.45, 0.625]) and labels == [1, 1, 2, 2, 3, 3, 4, 4]
    assert t1.quartiles([0.5, 0.5, 0.5, 0.5, 1.0])[1] == [1, 1, 1, 1, 4]


def test_t1a_reads_stored_ranks_per_quartile():
    queries = [{"doc_number": d} for d in "abcd"]
    stored = {system: {"a": 1, "b": 2, "c": None, "d": 1} for system in config.EVAL_SYSTEMS}
    out = t1.t1a(queries, [1, 1, 4, 4], stored)
    assert out["Q1"]["systems"]["bm25"] == {"n": 2, "hit@1": 0.5, "hit@10": 1.0, "hit@30": 1.0, "mrr@10": 0.75}
    assert out["Q2"]["systems"]["bm25"] == {"n": 0}
    assert all(c["ci95"] is None and c["n"] == 2 for c in out["Q4"]["comparisons"])
    assert all(c == {"system": c["system"], "baseline": c["baseline"], "n": 0} for c in out["Q2"]["comparisons"])


def test_t1b_ranks_every_system_with_the_mask(index):
    indexes = {"base": index, "ft": index}
    _, unmasked = t1.t1b(indexes, [QUERY], [{"rows": []}])
    result, runs = t1.t1b(indexes, [QUERY], [t1.mask(index, QUERY)])
    assert set(runs) == set(config.EVAL_SYSTEMS)
    # "groove depth tread" puts the target first; once it is hidden, "few" outranks the target.
    assert all(rows[0]["rank"] == 1 for rows in unmasked.values())
    assert all(rows[0]["rank"] > 1 for rows in runs.values())
    assert set(result["systems"]["bm25"]) == {"n", "hit@1", "hit@10", "hit@30", "hit@100", "mrr@10"}
    assert len(result["comparisons"]) == len(config.TIER_COMPARISONS)


def test_run_refuses_uncommitted_code(monkeypatch):
    monkeypatch.setattr(manifest, "git", lambda *args: "abc" if args[0] == "rev-parse" else " M claimtrace/t1.py")
    with pytest.raises(SystemExit, match="clean commit"):
        t1.run_t1("vehicles_en")


def test_run_refuses_to_overwrite_results(monkeypatch, tmp_path):
    monkeypatch.setattr(manifest, "git", lambda *args: "abc" if args[0] == "rev-parse" else "")
    monkeypatch.setattr(config, "RESULTS_ROOT", tmp_path)
    (tmp_path / "vehicles_en" / config.T1_DIR).mkdir(parents=True)
    (tmp_path / "vehicles_en" / config.T1_DIR / "t1.json").write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        t1.run_t1("vehicles_en")


def test_tables_show_empty_slices_and_missing_intervals(index):
    stored = {system: {"a": 1, "b": 2, "c": None, "d": 1} for system in config.EVAL_SYSTEMS}
    t1b_result, _ = t1.t1b({"base": index, "ft": index}, [QUERY], [t1.mask(index, QUERY)])
    t1b_result["best_overlap"] = {"median_before": 1.0, "median_after": 0.3333}
    md = t1.tables({"counts": {"queries": 4, "t1b_queries": 1, "t1b_left_out_no_description": 2,
                               "t1b_left_out_too_few_paragraphs": 1},
                    "t1a": {"boundaries": [0.5, 0.6, 0.7],
                            "quartiles": t1.t1a([{"doc_number": d} for d in "abcd"], [1, 1, 4, 4], stored)},
                    "t1b": t1b_result})
    assert "| Q2 | (0.500, 0.600] | bm25 | 0 | n/a | n/a | n/a | n/a |" in md
    assert "| Q2 | dense-ft | dense-base | 0 | n/a | none | n/a |" in md
    assert "| Q1 | dense-ft | dense-base | 2 | +0.000 | none | 0 / 0 / 2 |" in md
