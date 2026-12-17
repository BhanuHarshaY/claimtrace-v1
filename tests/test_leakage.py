from fractions import Fraction

from claimtrace import leakage


def test_words_are_lowercased_and_split_at_non_alphanumerics():
    assert leakage.words("A Tire, (claim 1); width_2 mm.") == ["a", "tire", "claim", "1", "width", "2", "mm"]


def test_highest_share_is_the_best_single_training_text():
    claim = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10"  # 3 distinct 8-grams
    # Text 1 holds the first two 8-grams, text 2 the third: shares are not added across texts.
    training = ["w1 w2 w3 w4 w5 w6 w7 w8 w9", "x w3 w4 w5 w6 w7 w8 w9 w10"]
    assert leakage.highest_shares([claim], training) == [Fraction(2, 3)]


def test_short_claim_overlaps_only_on_an_exact_normalized_match():
    assert leakage.highest_shares(["A tire.", "A wheel"], ["a TIRE", "a wheel rim"]) == [1, 0]


def test_distribution_bins_are_exact_and_the_last_includes_one():
    d = leakage.distribution([Fraction(0), Fraction(3, 10), Fraction(1, 2), Fraction(1)])
    assert d["bins"]["[0.3, 0.4)"] == 1 and d["bins"]["[0.5, 0.6)"] == 1 and d["bins"]["[0.9, 1.0]"] == 1
    assert sum(d["bins"].values()) == 4 and d["max"] == 1.0 and set(d) == {"bins", "p50", "p90", "p99", "max"}


def test_text_check_lists_every_claim_at_or_above_half(monkeypatch):
    training = ["w1 w2 w3 w4 w5 w6 w7 w8"]
    monkeypatch.setattr(leakage, "training_texts", lambda corpus: (training, {"corpus": corpus}))
    items = {"half": "w1 w2 w3 w4 w5 w6 w7 w8 zz",  # 1 of 2 8-grams
             "third": "w1 w2 w3 w4 w5 w6 w7 w8 zz yy"}  # 1 of 3
    result = leakage.text_check(items, "vehicles_en")
    assert result["overlaps"] == [{"id": "half", "share": 0.5}] and result["items_checked"] == 2
