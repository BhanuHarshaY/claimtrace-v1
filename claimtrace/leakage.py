"""Text leakage check (protocol "Rules for every tier", D-032): a claim overlaps a training text if at
least half of its distinct word 8-grams appear in that one text."""
import re
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from claimtrace import config
from claimtrace.data import data_hash, load_patents
from claimtrace.evaluate import make_split
from claimtrace.index import abstract_text


def words(text: str) -> list[str]:
    """Lowercased words; every character that is not a letter or digit separates words."""
    return re.sub(r"[\W_]+", " ", text.lower()).split()


def ngrams(tokens: list[str]) -> set[tuple[str, ...]]:
    n = config.LEAK_NGRAM
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def highest_shares(claims: list[str], training: list[str]) -> list[Fraction]:
    """Per claim: the highest share of its distinct 8-grams found in one training text.

    A claim shorter than 8 words has no 8-gram: its share is 1 on an exact normalized match, else 0.
    Shares are exact fractions, so a share of exactly one half is never lost to rounding.
    """
    texts_of = defaultdict(set)
    for i, text in enumerate(training):
        for gram in ngrams(words(text)):
            texts_of[gram].add(i)
    exact = {" ".join(words(text)) for text in training}
    shares = []
    for claim in claims:
        tokens = words(claim)
        if len(tokens) < config.LEAK_NGRAM:
            shares.append(Fraction(" ".join(tokens) in exact))
            continue
        grams = ngrams(tokens)
        hits = Counter(i for gram in grams for i in texts_of.get(gram, ()))
        shares.append(Fraction(max(hits.values(), default=0), len(grams)))
    return shares


def distribution(shares: list[Fraction]) -> dict:
    """Counts in 0.1-wide bins (the last one includes 1.0), the predeclared percentiles, and the maximum."""
    n_bins = round(1 / config.LEAK_BIN_WIDTH)
    counts = Counter(min(int(s * n_bins), n_bins - 1) for s in shares)
    width = Fraction(str(config.LEAK_BIN_WIDTH))
    bins = {f"[{float(b * width):.1f}, {float((b + 1) * width):.1f}{']' if b == n_bins - 1 else ')'}": counts[b]
            for b in range(n_bins)}
    values = np.array([float(s) for s in shares])
    return {"bins": bins, **{f"p{p}": round(float(np.percentile(values, p)), 4) for p in config.LEAK_PERCENTILES},
            "max": round(float(values.max()), 4)}


def training_texts(corpus: str) -> tuple[list[str], dict]:
    """Every claim item and abstract passage of the corpus's train-split patents: the texts an encoder saw."""
    data_dir = config.corpus_settings(corpus)["data_dir"]
    patents = load_patents(data_dir, quiet=True)
    train = set(make_split(patents)["train"])
    chosen = [p for p in patents if p.doc_number in train]
    claims = [c.text for p in chosen for c in p.claims]
    abstracts = [abstract_text(p) for p in chosen if abstract_text(p)]
    return claims + abstracts, {"corpus": corpus, "data_hash": data_hash(data_dir), "patents": len(chosen),
                                "claim_items": len(claims), "abstract_passages": len(abstracts)}


def text_check(items: dict[str, str], corpus: str) -> dict:
    """The text check of every item (ID -> text) against the corpus's training texts; lists every overlap."""
    training, trained_on = training_texts(corpus)
    shares = highest_shares(list(items.values()), training)
    threshold = Fraction(str(config.LEAK_MIN_SHARE))
    return {"training_texts": trained_on, "items_checked": len(items), "ngram": config.LEAK_NGRAM,
            "min_share": config.LEAK_MIN_SHARE,
            "overlaps": [{"id": i, "share": round(float(s), 4)} for i, s in zip(items, shares) if s >= threshold],
            "highest_share": distribution(shares)}
