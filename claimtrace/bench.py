"""Time filtered hybrid search: pre-filter (the real search path) against a naive post-filter."""
import json
import platform
import statistics
import time

import numpy as np

from claimtrace import config
from claimtrace.index import Index, encode, tokenize
from claimtrace.search import (Filters, bm25_scores, dense_scores, passes, patent_mask, ranking,
                               rrf, search_encoded, to_results)


def median_ms(fn, runs: int = config.BENCH_RUNS) -> float:
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def allowed_rows(index: Index, filters: Filters) -> np.ndarray:
    return np.flatnonzero(patent_mask(index.patents, filters)[index.passage_patent])


def post_filter(index: Index, query: str, q: np.ndarray, filters: Filters, k: int) -> list:
    """Naive baseline: rank every patent, then walk down dropping those that fail the filters."""
    rows = np.arange(len(index.texts))
    dense, evidence = dense_scores(index, q, rows)
    bm25_best, _ = bm25_scores(index, query, rows)
    fused = rrf(ranking(dense), ranking(bm25_best), n_patents=len(index.patents))
    kept = []
    for row in ranking(fused):
        if passes(index.patents[row], filters):
            kept.append(row)
            if len(kept) == k:
                break
    return to_results(index, np.array(kept, dtype=np.int64), fused, evidence)


def time_query(index: Index, query: str, q: np.ndarray, filters: Filters, k: int) -> dict:
    rows = allowed_rows(index, filters)
    token_ids = index.bm25.get_tokens_ids(tokenize([query], index.lang)[0])
    pre = {r.doc_number for r in search_encoded(index, query, q, filters, "hybrid", k)}
    post = {r.doc_number for r in post_filter(index, query, q, filters, k)}
    return {
        "prefilter_ms": median_ms(lambda: search_encoded(index, query, q, filters, "hybrid", k)),
        "mask_ms": median_ms(lambda: allowed_rows(index, filters)),
        "dense_ms": median_ms(lambda: dense_scores(index, q, rows)),
        "bm25_ms": median_ms(lambda: bm25_scores(index, query, rows)),
        # bm25s scores every passage before any mask; this part cannot shrink with filters.
        "bm25_raw_ms": median_ms(lambda: index.bm25.get_scores(token_ids)),
        "postfilter_ms": median_ms(lambda: post_filter(index, query, q, filters, k)),
        "top_k_overlap": len(pre & post),
    }


def summarize(name: str, filters: Filters, index: Index, per_query: list[dict]) -> dict:
    """Each timing: median over queries of each query's median over runs."""
    summary = {"config": name, "filters": filters.__dict__,
               "candidate_patents": int(patent_mask(index.patents, filters).sum()),
               "candidate_passages": len(allowed_rows(index, filters))}
    for key in ("prefilter_ms", "mask_ms", "dense_ms", "bm25_ms", "bm25_raw_ms", "postfilter_ms"):
        summary[key] = round(statistics.median(r[key] for r in per_query), 3)
    summary["top_k_overlap_mean"] = statistics.mean(r["top_k_overlap"] for r in per_query)
    summary["per_query"] = per_query
    return summary


def markdown(rows: list[dict], k: int) -> str:
    lines = ["| filter | candidate patents | candidate passages | pre-filter ms | mask ms | dense ms "
             f"| BM25 ms | bm25s raw ms | post-filter ms | post / pre | top-{k} overlap |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['config']} | {r['candidate_patents']} | {r['candidate_passages']} "
                     f"| {r['prefilter_ms']:.2f} | {r['mask_ms']:.2f} | {r['dense_ms']:.2f} "
                     f"| {r['bm25_ms']:.2f} | {r['bm25_raw_ms']:.3f} | {r['postfilter_ms']:.2f} "
                     f"| {r['postfilter_ms'] / r['prefilter_ms']:.2f} "
                     f"| {r['top_k_overlap_mean']:.2f} |")
    return "\n".join(lines)


def run_bench(corpus: str) -> None:
    index = Index.load(corpus)
    model = index.encoder
    queries, k = config.BENCH_QUERIES, config.BENCH_K
    configs = {name: Filters(**spec) for name, spec in config.BENCH_FILTERS.items()}
    vectors = [encode(model, [query])[0] for query in queries]
    for _ in range(config.BENCH_WARMUP_PASSES):
        for query, q in zip(queries, vectors):
            for filters in configs.values():
                search_encoded(index, query, q, filters, "hybrid", k)
                post_filter(index, query, q, filters, k)

    encode_ms = [median_ms(lambda: encode(model, [query]), runs=1) for query in queries]
    rows = [summarize(name, filters, index,
                      [time_query(index, query, q, filters, k) for query, q in zip(queries, vectors)])
            for name, filters in configs.items()]

    out = {
        "machine": f"{platform.platform()} {platform.machine()}",
        "device": str(model.device),
        "patents": len(index.patents),
        "passages": len(index.texts),
        "rank": "hybrid", "k": k, "runs": config.BENCH_RUNS,
        "warmup_passes": config.BENCH_WARMUP_PASSES,
        "queries": queries,
        "encode_ms_per_query": [round(t, 3) for t in encode_ms],
        "encode_ms_median": round(statistics.median(encode_ms), 3),
        "configs": rows,
    }
    path = config.results_dir(corpus) / "bench.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str))
    print(f"query encode (once per query, not in the times below): "
          f"median {out['encode_ms_median']:.2f} ms over {len(queries)} queries")
    print(f"times: median over {len(queries)} queries of the median of {config.BENCH_RUNS} runs, k={k}\n")
    print(markdown(rows, k))
    print(f"\ntop-{k} overlap: mean shared patents, order ignored. Order differs because the "
          "pre-filter fuses RRF ranks among eligible patents only.")
    print(f"wrote {path}")
