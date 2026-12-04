import zlib
from datetime import date

import bm25s
import numpy as np
import pytest

from claimtrace.data import Patent, parse_claims
from claimtrace.index import Index, build_passages, encode, tokenize
from claimtrace.search import Filters, passes, search


class FakeEncoder:
    """Hashed bag of words, so tests never load the real model."""

    def encode(self, texts, **_):
        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                out[i, zlib.crc32(word.encode()) % 32] += 1
        return out + 1e-6


def make_patent(doc, title, abstract, cpc, day, claim):
    return Patent(doc, title, abstract, [f"{abstract} paragraph"], parse_claims([claim]), cpc,
                  date(2024, 3, day))


@pytest.fixture(scope="module")
def index():
    patents = [
        make_patent("1", "TIRE", "tread groove rubber", "B60C1100FI", 7, "1 . A tire with a tread groove."),
        make_patent("2", "TIRE", "bead wire rubber", "B60C1500FI", 14, "a bead wire wound in a ring;"),
        make_patent("3", "WHEEL", "rim spoke hub", "B60B100FI", 21, "1 . A wheel with a spoke."),
        make_patent("4", "TRAILER HITCH", "hitch ball coupling", "B60D100FI", 28, "1 . A hitch."),
    ]
    texts = build_passages(patents)[3]
    bm25 = bm25s.BM25()
    bm25.index(tokenize(texts, "en"), show_progress=False)
    return Index(patents, encode(FakeEncoder(), texts), bm25, {"source": "hub", "id": "not-a-model"}, lang="en")


FILTERS = [
    Filters(cpc=["B60C"]),
    Filters(cpc=["b60b", "B60D"]),
    Filters(keywords=["tread", "rubber"], kw_mode="all"),
    Filters(keywords=["spoke", "hitch"], kw_mode="any"),
    Filters(title="  tire "),
    Filters(before=date(2024, 3, 21)),
    Filters(cpc=["B60C"], keywords=["bead"], before=date(2024, 3, 15)),
]


@pytest.mark.parametrize("rank", ["hybrid", "dense", "bm25"])
@pytest.mark.parametrize("filters", FILTERS)
def test_no_result_violates_filters(index, rank, filters):
    # bm25 gets no model: it must not need one (the index's model id does not exist).
    model = None if rank == "bm25" else FakeEncoder()
    results = search(index, "tire tread rubber wheel hitch bead", filters, rank, k=10, model=model)
    allowed = {p.doc_number for p in index.patents if passes(p, filters)}
    assert {r.doc_number for r in results} <= allowed
    if rank != "bm25":
        assert {r.doc_number for r in results} == allowed


@pytest.mark.parametrize("rank", ["hybrid", "dense", "bm25"])
def test_exclude_doc(index, rank):
    model = None if rank == "bm25" else FakeEncoder()
    results = search(index, "tire tread groove", Filters(), rank, k=10, exclude_doc="1", model=model)
    assert results and "1" not in {r.doc_number for r in results}
