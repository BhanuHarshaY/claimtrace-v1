"""Filter mask, per-ranker scoring, max-reduction to patents, RRF fusion."""
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from claimtrace import config
from claimtrace.data import Patent, normalize_title
from claimtrace.index import Index, encode, tokenize


@dataclass
class Filters:
    cpc: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    kw_mode: str = "all"
    title: str | None = None
    before: date | None = None


@dataclass
class Result:
    rank: int
    doc_number: str
    title: str
    cpc: str
    pub_date: str
    score: float
    evidence_kind: str
    evidence_ref: str
    evidence_text: str


def has_keyword(text: str, keyword: str) -> bool:
    return re.search(rf"\b{re.escape(keyword.lower())}\b", text) is not None


def passes(p: Patent, f: Filters) -> bool:
    if f.cpc and not any(p.cpc.startswith(prefix.upper()) for prefix in f.cpc):
        return False
    if f.keywords:
        text = f"{p.title} {p.abstract}".lower()
        hits = [has_keyword(text, kw) for kw in f.keywords]
        if not (all(hits) if f.kw_mode == "all" else any(hits)):
            return False
    if f.title is not None and normalize_title(p.title) != normalize_title(f.title):
        return False
    # A document without a date never passes a date filter (D-041).
    return f.before is None or (p.pub_date is not None and p.pub_date < f.before)


def patent_mask(patents: list[Patent], f: Filters) -> np.ndarray:
    return np.array([passes(p, f) for p in patents], dtype=bool)


def reduce_max(scores: np.ndarray, rows: np.ndarray, passage_patent: np.ndarray,
               n_patents: int) -> tuple[np.ndarray, np.ndarray]:
    """Per patent: the best passage score (-inf if none) and that passage's row (-1 if none)."""
    order = np.argsort(-scores, kind="stable")
    patent_ids, first = np.unique(passage_patent[rows][order], return_index=True)
    best = np.full(n_patents, -np.inf)
    best_row = np.full(n_patents, -1)
    best[patent_ids] = scores[order][first]
    best_row[patent_ids] = rows[order][first]
    return best, best_row


def ranking(best: np.ndarray) -> np.ndarray:
    ranked = np.flatnonzero(np.isfinite(best))
    return ranked[np.argsort(-best[ranked], kind="stable")]


def dense_scores(index: Index, q: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Only allowed rows are scored, so a narrow filter means less work.
    return reduce_max(index.emb[rows] @ q, rows, index.passage_patent, len(index.patents))


def bm25_scores(index: Index, query: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids = index.bm25.get_tokens_ids(tokenize([query], index.lang)[0])
    if not ids:
        return np.full(len(index.patents), -np.inf), np.full(len(index.patents), -1)
    # bm25s scores every passage, so filters do not reduce BM25 work here.
    scores = index.bm25.get_scores(ids)[rows]
    hit = scores > 0
    return reduce_max(scores[hit], rows[hit], index.passage_patent, len(index.patents))


def rrf(*rankings: np.ndarray, n_patents: int) -> np.ndarray:
    fused = np.zeros(n_patents)
    seen = np.zeros(n_patents, dtype=bool)
    for ranked in rankings:
        fused[ranked] += 1.0 / (config.RRF_K + np.arange(1, len(ranked) + 1))
        seen[ranked] = True
    fused[~seen] = -np.inf
    return fused


def to_results(index: Index, order: np.ndarray, score: np.ndarray,
               evidence: np.ndarray) -> list[Result]:
    results = []
    for position, row in enumerate(order, start=1):
        p, passage = index.patents[row], evidence[row]
        pub_date = p.pub_date.isoformat() if p.pub_date else ""
        results.append(Result(position, p.doc_number, p.title, p.cpc, pub_date,
                              float(score[row]), str(index.kinds[passage]),
                              index.refs[passage], index.texts[passage]))
    return results


def search(index: Index, query: str, filters: Filters | None = None, rank: str = "hybrid",
           k: int = config.DEFAULT_K, kinds: list[str] | None = None,
           exclude_doc: str | None = None, model=None) -> list[Result]:
    """`model` is only for tests; normal use encodes with the index's own model."""
    q = None if rank == "bm25" else encode(model or index.encoder, [query])[0]
    return search_encoded(index, query, q, filters, rank, k, kinds, exclude_doc)


def search_encoded(index: Index, query: str, q: np.ndarray | None, filters: Filters | None = None,
                   rank: str = "hybrid", k: int = config.DEFAULT_K, kinds: list[str] | None = None,
                   exclude_doc: str | None = None, exclude_passages: list[int] | None = None) -> list[Result]:
    """Search with the query vector already computed, so encoding can be timed apart.

    `exclude_passages` (passage rows) hides passages from scoring only; BM25 statistics stay those of the index.
    """
    allowed = patent_mask(index.patents, filters or Filters())
    if exclude_doc is not None:
        allowed[index.by_doc[exclude_doc]] = False
    passage_ok = allowed[index.passage_patent]
    if kinds:
        passage_ok &= np.isin(index.kinds, kinds)
    if exclude_passages:
        passage_ok[exclude_passages] = False
    rows = np.flatnonzero(passage_ok)
    if rows.size == 0:
        return []

    if rank == "bm25":
        score, evidence = bm25_scores(index, query, rows)
    else:
        score, evidence = dense_scores(index, q, rows)
        if rank == "hybrid":
            bm25_best, _ = bm25_scores(index, query, rows)
            score = rrf(ranking(score), ranking(bm25_best), n_patents=len(index.patents))
    return to_results(index, ranking(score)[:k], score, evidence)
