"""T1 stress tests on the T0 test queries: T1a word-overlap quartiles, T1b masked evidence."""
import time

import numpy as np

from claimtrace import config
from claimtrace.evaluate import (compare_tier, comparison_cells, load_runs, make_queries, make_split, md_table,
                                 metric_cells, metrics, overlap_shares, own_rows, passage_shares, target_rank)
from claimtrace.index import Index, encode, index_identity, sha256_file
from claimtrace.manifest import require_clean, write_json, write_jsonl
from claimtrace.search import Filters

MRR = f"mrr@{config.MRR_K}"
T1A_KEYS = [f"hit@{k}" for k in config.HIT_KS] + [MRR]
T1B_KEYS = [f"hit@{k}" for k in config.T1B_HIT_KS] + [MRR]


def quartiles(overlaps: list[float]) -> tuple[np.ndarray, list[int]]:
    """Boundaries, and each query's quartile: 1 at or below the 25th percentile, 4 above the 75th."""
    bounds = np.percentile(overlaps, config.T1A_PERCENTILES)
    return bounds, [1 + int(np.searchsorted(bounds, x)) for x in overlaps]


def t1a(queries: list[dict], quartile: list[int], stored: dict[str, dict]) -> dict:
    """Per quartile: each system's metrics from the stored T0 ranks, and the four comparisons."""
    runs = {system: [{"doc_number": q["doc_number"], "rank": ranks[q["doc_number"]]} for q in queries]
            for system, ranks in stored.items()}
    out = {}
    for k in range(1, len(config.T1A_PERCENTILES) + 2):
        rows = [i for i, x in enumerate(quartile) if x == k]
        out[f"Q{k}"] = {"systems": {s: metrics([r[i]["rank"] for i in rows]) for s, r in runs.items()},
                        "comparisons": compare_tier(runs, rows)}
    return out


def mask(index: Index, query: dict) -> dict | None:
    """The target's abstract passage and its 3 description paragraphs with the highest overlap with the
    query, ties to the earlier paragraph. None if the target has fewer than 4 paragraphs."""
    paragraphs = own_rows(index, query["doc_number"], ["description"])
    if len(paragraphs) < config.T1B_MIN_PARAGRAPHS:
        return None
    shares = passage_shares(index, query["text"], paragraphs)
    # sorted() is stable, so among equal shares the earlier paragraph comes first.
    top = sorted(range(len(paragraphs)), key=lambda i: -shares[i])[: config.T1B_MASKED_PARAGRAPHS]
    rows = [int(r) for r in own_rows(index, query["doc_number"], ["abstract"])]
    rows += [int(paragraphs[i]) for i in sorted(top)]
    return {"rows": rows, "refs": [index.refs[r] for r in rows],
            "best_after": max(s for i, s in enumerate(shares) if i not in top)}


def t1b(indexes: dict[str, Index], queries: list[dict], masks: list[dict]) -> tuple[dict, dict]:
    """Each system's target ranks with the masked passages hidden from scoring."""
    runs = {}
    for system, (index_name, rank) in config.EVAL_SYSTEMS.items():
        index = indexes[index_name]
        vectors = [None] * len(queries) if rank == "bm25" else encode(index.encoder, [q["text"] for q in queries])
        runs[system] = [{"doc_number": q["doc_number"],
                         "rank": target_rank(index, q, vector, rank, Filters(), m["rows"])}
                        for q, vector, m in zip(queries, vectors, masks)]
    result = {"systems": {s: metrics([r["rank"] for r in rows], config.T1B_HIT_KS) for s, rows in runs.items()},
              "comparisons": compare_tier(runs, list(range(len(queries))))}
    return result, runs


def settings() -> dict:
    return {"kinds": config.EVAL_KINDS, "t1a_percentiles": config.T1A_PERCENTILES, "t1a_hit_ks": config.HIT_KS,
            "t1b_min_paragraphs": config.T1B_MIN_PARAGRAPHS, "t1b_masked_paragraphs": config.T1B_MASKED_PARAGRAPHS,
            "t1b_hit_ks": config.T1B_HIT_KS, "mrr_k": config.MRR_K, "rrf_k": config.RRF_K,
            "comparisons": config.TIER_COMPARISONS, "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES,
            "seed": config.SEED, "min_ci_queries": config.MIN_CI_QUERIES}


def overlap_range(bounds: list[float], k: int) -> str:
    if k == 1:
        return f"≤ {bounds[0]:.3f}"
    if k == len(bounds) + 1:
        return f"> {bounds[-1]:.3f}"
    return f"({bounds[k - 2]:.3f}, {bounds[k - 1]:.3f}]"


def tables(result: dict) -> str:
    c, t1a_, t1b_ = result["counts"], result["t1a"], result["t1b"]
    quartile_names = list(t1a_["quartiles"])
    lines = ["### Queries", ""] + md_table(
        ["T0 test queries", "T1b queries", "left out: no description",
         f"left out: 1 to {config.T1B_MIN_PARAGRAPHS - 1} paragraphs"],
        [[c["queries"], c["t1b_queries"], c["t1b_left_out_no_description"], c["t1b_left_out_too_few_paragraphs"]]])
    lines += ["", "### T1a: metrics per word-overlap quartile (stored T0 ranks)", ""] + md_table(
        ["quartile", "overlap", "system", "n", "Hit@1", "Hit@10", "Hit@30", "MRR@10"],
        [[q, overlap_range(t1a_["boundaries"], k), system, m["n"], *metric_cells(m, T1A_KEYS)]
         for k, q in enumerate(quartile_names, 1) for system, m in t1a_["quartiles"][q]["systems"].items()])
    lines += ["", "### T1a: comparisons on MRR@10 per quartile", ""] + md_table(
        ["quartile", "system", "baseline", "n", "ΔMRR@10", "95% CI", "wins / losses / ties"],
        [[q, x["system"], x["baseline"], x["n"], *comparison_cells(x)]
         for q in quartile_names for x in t1a_["quartiles"][q]["comparisons"]])
    lines += ["", "### T1b: masked evidence (a stress test of lexical matching, not a headline number)", ""]
    lines += md_table(["system", "n", "Hit@1", "Hit@10", "Hit@30", "Hit@100", "MRR@10"],
                      [[system, m["n"], *metric_cells(m, T1B_KEYS)] for system, m in t1b_["systems"].items()])
    lines += ["", "### T1b: comparisons on MRR@10", ""] + md_table(
        ["system", "baseline", "n", "ΔMRR@10", "95% CI", "wins / losses / ties"],
        [[x["system"], x["baseline"], x["n"], *comparison_cells(x)] for x in t1b_["comparisons"]])
    lines += ["", "### T1b: target's best overlap with the query, median over T1b queries", ""] + md_table(
        ["before masking", "after masking"],
        [[f"{t1b_['best_overlap']['median_before']:.3f}", f"{t1b_['best_overlap']['median_after']:.3f}"]])
    return "\n".join(lines) + "\n"


def run_t1(corpus: str) -> None:
    record = require_clean()
    out_dir = config.results_dir(corpus) / config.T1_DIR
    if (out_dir / "t1.json").exists():
        raise SystemExit(f"{out_dir / 't1.json'} exists and T1 runs once. To re-run after a bug, delete "
                         f"{out_dir} and list the bug, the fix and the old numbers under Amendments")
    start = time.perf_counter()
    indexes = {name: Index.load(corpus, name) for name in (config.INDEX_NAME, config.FT_INDEX_NAME)}
    base = indexes[config.INDEX_NAME]
    split = make_split(base.patents)
    queries = make_queries(base, split["test"], config.corpus_settings(corpus)["same_cpc_min_patents"])
    stored = load_runs(corpus)
    if any(set(ranks) != {q["doc_number"] for q in queries} for ranks in stored.values()):
        raise SystemExit("the stored T0 runs do not hold exactly the T0 test queries; run eval --check")

    overlaps = overlap_shares(base, queries)
    bounds, quartile = quartiles(overlaps)
    # Both indexes hold the same patents (data hash checked on load), so masked rows apply to both.
    masks = [mask(base, q) for q in queries]
    kept = [i for i, m in enumerate(masks) if m]
    t1b_result, runs = t1b(indexes, [queries[i] for i in kept], [masks[i] for i in kept])
    t1b_result["best_overlap"] = {
        "median_before": round(float(np.median([overlaps[i] for i in kept])), 4),
        "median_after": round(float(np.median([masks[i]["best_after"] for i in kept])), 4)}
    paragraphs = [len(own_rows(base, q["doc_number"], ["description"])) for q in queries]
    result = {
        "counts": {"queries": len(queries), "t1b_queries": len(kept),
                   "t1b_left_out_no_description": paragraphs.count(0),
                   "t1b_left_out_too_few_paragraphs": sum(0 < n < config.T1B_MIN_PARAGRAPHS for n in paragraphs)},
        "t1a": {"boundaries": [round(float(b), 4) for b in bounds], "quartiles": t1a(queries, quartile, stored)},
        "t1b": t1b_result,
        "settings": settings(),
        "indexes": {name: index_identity(corpus, name) for name in indexes},
        "inputs_sha256": {f"runs/{s}.jsonl": sha256_file(config.results_dir(corpus) / "runs" / f"{s}.jsonl")
                          for s in config.EVAL_SYSTEMS},
        **record,
    }
    write_jsonl(out_dir / "queries.jsonl", [
        {"doc_number": q["doc_number"], "overlap": round(o, 4), "quartile": f"Q{k}", "t1b": m is not None,
         "masked": m["refs"] if m else None, "best_overlap_after": round(m["best_after"], 4) if m else None}
        for q, o, k, m in zip(queries, overlaps, quartile, masks)])
    for system, rows in runs.items():
        write_jsonl(out_dir / "runs" / f"{system}.jsonl", rows)
    write_json(out_dir / "t1.json", result)
    (out_dir / "metrics.md").write_text(tables(result))
    print(tables(result))
    print(f"wrote {out_dir.relative_to(config.ROOT)}/metrics.md  total {time.perf_counter() - start:.1f}s")
