import numpy as np
import pytest
from fakes import FakeEncoder

from claimtrace import config, t2b
from claimtrace.search import search_encoded

PARAGRAPHS = {"p1": "tread groove rubber", "p2": "hub spoke rim", "p3": "tread wear"}


def claim(i, app, text, x, a, dependent=False):
    return {"id": f"{app}:{i}", "application": app, "text": text, "x": x, "a": a, "dependent": dependent}


@pytest.fixture
def index():
    return t2b.paragraph_index(PARAGRAPHS, t2b.paragraph_bm25(PARAGRAPHS), FakeEncoder(), {"source": "test"})


@pytest.mark.parametrize("x, a, credit", [(0.9, 0.1, 1.0), (0.1, 0.9, 0.0), (0.4, 0.4, 0.5),
                                          (-np.inf, -np.inf, 0.5), (-np.inf, 0.1, 0.0)])
def test_pairwise_credit(x, a, credit):
    assert t2b.pairwise(x, a) == credit


def test_paragraphs_are_dateless_documents(index):
    results = search_encoded(index, "tread", None, None, "bm25", k=10)
    assert {r.doc_number for r in results} == {"p1", "p3"} and {r.pub_date for r in results} == {""}


def test_bm25_leaves_a_paragraph_without_shared_words_unscored(index):
    [row] = t2b.run_system(index, "bm25", [claim(1, "E1", "tread groove", "p1", "p2")], None)
    assert row == {"claim": "E1:1", "x_rank": 1, "a_rank": None, "pairwise": 1.0}


def test_every_rank_mode_scores_both_paragraphs_or_ranks_them_last(index):
    claims = [claim(1, "E1", "spoke rim", "p1", "p2")]  # A shares the words: a lexical trap
    t2b.mark_lexical_traps(index, claims)
    assert claims[0]["lexical_trap"] and (claims[0]["overlap_x"], claims[0]["overlap_a"]) == (0.0, 1.0)
    for rank in ("bm25", "dense", "hybrid"):
        [row] = t2b.run_system(index, rank, claims, FakeEncoder())
        assert row["pairwise"] == 0.0 and row["a_rank"] == 1


@pytest.mark.parametrize("low, high, verdict", [(0.51, 0.6, "above"), (0.4, 0.49, "below"),
                                                (0.45, 0.55, "inconclusive"), (0.5, 0.6, "inconclusive")])
def test_versus_chance_needs_the_interval_to_exclude_one_half(low, high, verdict):
    assert t2b.versus_chance(low, high) == verdict


def test_evaluate_reports_slices_chance_and_four_comparisons():
    claims = [claim(i, f"E{i % 3}", "t", "p1", "p2", dependent=i % 2 == 0) | {"lexical_trap": i < 2}
              for i in range(6)]
    runs = {s: [{"claim": c["id"], "x_rank": 1, "a_rank": 2, "pairwise": 1.0} for c in claims]
            for s in config.EVAL_SYSTEMS}
    runs["bm25"] = [{**r, "x_rank": None, "pairwise": 0.5} for r in runs["bm25"]]
    result = t2b.evaluate(claims, runs)
    overall = result["systems"]["hybrid-base"]["overall"]
    assert overall["pairwise_accuracy"] == 1.0 and overall["vs_chance"] == "above"
    assert result["systems"]["bm25"]["overall"]["vs_chance"] == "inconclusive"
    assert [result["systems"]["bm25"][s]["n"] for s in t2b.SLICES] == [2, 3, 3]
    [fusion_vs_bm25] = [c for c in result["comparisons"] if c["baseline"] == "bm25"]
    assert fusion_vs_bm25["applications"] == 3 and fusion_vs_bm25["wins"] == 6 and fusion_vs_bm25["excludes_zero"]
    result["counts"] = {"claims": 6, "applications": 3, "paragraphs": 2, "dependent_claims": 3, "lexical_trap_claims": 2}
    assert "| hybrid-base | bm25 | 6 | 3 | +0.500 | [+0.500, +0.500] | yes | 6 / 0 / 0 |" in t2b.tables(result)
