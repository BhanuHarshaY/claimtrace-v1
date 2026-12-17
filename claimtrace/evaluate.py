"""Part 3 evaluation: group split, claim queries, exact target ranks, metrics, slices."""
import json
import random
import time
from collections import Counter, defaultdict

import numpy as np

from claimtrace import config
from claimtrace.data import Patent, normalize_title
from claimtrace.index import Index, build_index, encode, tokenize
from claimtrace.search import Filters, search_encoded
from claimtrace.train import train, training_pairs


def group_key(p: Patent) -> tuple[str, str]:
    # Title alone would lump unrelated patents together: TIRE covers 47 of them.
    return normalize_title(p.title), normalize_title(p.abstract)[: config.GROUP_ABSTRACT_CHARS]


def make_split(patents: list[Patent]) -> dict:
    groups = defaultdict(list)
    for p in patents:
        groups[group_key(p)].append(p.doc_number)
    keys = sorted(groups)
    random.Random(config.SEED).shuffle(keys)
    n_test = round(len(keys) * config.EVAL_TEST_FRACTION)
    split = {
        "seed": config.SEED,
        "groups": len(keys),
        "groups_with_more_than_one_patent": sum(len(groups[k]) > 1 for k in keys),
        "train": sorted(doc for k in keys[n_test:] for doc in groups[k]),
        "test": sorted(doc for k in keys[:n_test] for doc in groups[k]),
    }
    check_split(patents, split)
    return split


def check_split(patents: list[Patent], split: dict) -> None:
    """Recompute groups from the patents, so the check does not trust the split code."""
    group_of = {p.doc_number: group_key(p) for p in patents}
    shared_docs = set(split["train"]) & set(split["test"])
    shared_groups = {group_of[d] for d in split["train"]} & {group_of[d] for d in split["test"]}
    print(f"split check: {len(shared_docs)} doc numbers and {len(shared_groups)} groups "
          "in both train and test")
    assert not shared_docs and not shared_groups, "train/test leak"


def make_queries(index: Index, test_docs: list[str], same_cpc_min_patents: int) -> list[dict]:
    """Query = the test patent's first non-cancelled claim item; target = that patent."""
    sizes = Counter(p.cpc[:4] for p in index.patents)
    queries = []
    for doc in test_docs:
        p = index.patents[index.by_doc[doc]]
        if p.claims:
            queries.append({"doc_number": doc, "text": p.claims[0].text,
                            "headless": p.claims[0].headless, "subclass": p.cpc[:4],
                            "same_cpc_slice": sizes[p.cpc[:4]] >= same_cpc_min_patents})
    return queries


def target_rank(index: Index, query: dict, vector, rank: str, filters: Filters,
                exclude_passages: list[int] | None = None) -> int | None:
    results = search_encoded(index, query["text"], vector, filters, rank, len(index.patents),
                             config.EVAL_KINDS, exclude_passages=exclude_passages)
    return next((r.rank for r in results if r.doc_number == query["doc_number"]), None)


def run_system(index: Index, rank: str, queries: list[dict]) -> list[dict]:
    texts = [q["text"] for q in queries]
    vectors = [None] * len(queries) if rank == "bm25" else encode(index.encoder, texts)
    rows = []
    for q, vector in zip(queries, vectors):
        same_cpc = Filters(cpc=[q["subclass"]])
        rows.append({"doc_number": q["doc_number"], "headless": q["headless"],
                     "same_cpc_slice": q["same_cpc_slice"],
                     "rank": target_rank(index, q, vector, rank, Filters()),
                     "rank_same_cpc": target_rank(index, q, vector, rank, same_cpc)
                     if q["same_cpc_slice"] else None})
    return rows


def metrics(ranks: list[int | None], ks: tuple[int, ...] = config.HIT_KS) -> dict:
    """A missing rank (target never scored) counts as a miss."""
    if not ranks:
        return {"n": 0}
    r = np.array([np.inf if x is None else x for x in ranks], dtype=float)
    out = {"n": len(r)}
    for k in ks:
        out[f"hit@{k}"] = round(float(np.mean(r <= k)), 4)
    out[f"mrr@{config.MRR_K}"] = round(float(np.mean(np.where(r <= config.MRR_K, 1 / r, 0))), 4)
    return out


def slice_metrics(rows: list[dict], bm25_miss: set[str]) -> dict:
    return {
        "overall": metrics([r["rank"] for r in rows]),
        "same_cpc": metrics([r["rank_same_cpc"] for r in rows if r["same_cpc_slice"]]),
        "bm25_miss": metrics([r["rank"] for r in rows if r["doc_number"] in bm25_miss]),
    }


def query_stats(index: Index, split: dict, queries: list[dict]) -> dict:
    lengths = [len(ids) for ids in index.encoder.tokenizer([q["text"] for q in queries])["input_ids"]]
    long = sum(n > index.encoder.max_seq_length for n in lengths)
    return {"queries": len(queries), "headless": sum(q["headless"] for q in queries),
            "same_cpc_slice": sum(q["same_cpc_slice"] for q in queries),
            "longer_than_max_seq_length": long, "max_seq_length": index.encoder.max_seq_length,
            "share_longer": round(long / len(queries), 4),
            "train_pairs": len(training_pairs(index, split["train"]))}


def reciprocal(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank <= config.MRR_K else 0.0


def bootstrap_ci(values: np.ndarray, groups: np.ndarray | None = None) -> tuple[float, float]:
    """95% percentile interval of the mean of values, resampling groups with replacement (seed 13). Unrounded,
    so a decision such as "excludes zero" never depends on rounding.

    Without groups each value is its own group. With groups (T2b: applications), a resample draws whole
    groups, and its statistic is the mean over every value of the drawn groups.
    """
    _, group = np.unique(np.arange(len(values)) if groups is None else groups, return_inverse=True)
    sums, sizes = np.bincount(group, weights=values), np.bincount(group)
    rng = np.random.default_rng(config.SEED)
    draws = rng.integers(0, len(sums), (config.BOOTSTRAP_RESAMPLES, len(sums)))
    low, high = np.percentile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [2.5, 97.5])
    return float(low), float(high)


def paired_bootstrap(new: list[dict], old: list[dict], key: str, rows: list[int]) -> dict:
    """Delta MRR@10 with a 95% CI from resampling queries; wins/losses/ties compare full ranks."""
    diff = np.array([reciprocal(new[i][key]) - reciprocal(old[i][key]) for i in rows])
    # A target that was never scored ranks below every scored target; two unscored targets tie.
    a = np.array([np.inf if new[i][key] is None else new[i][key] for i in rows])
    b = np.array([np.inf if old[i][key] is None else old[i][key] for i in rows])
    return {"n": len(rows), "delta_mrr@10": round(float(diff.mean()), 4),
            "ci95": [round(bound, 4) for bound in bootstrap_ci(diff)],
            "wins": int((a < b).sum()), "losses": int((a > b).sum()), "ties": int((a == b).sum())}


def compare_tier(runs: dict, rows: list[int]) -> list[dict]:
    """The protocol's four comparisons on MRR@10 over the given query rows."""
    out = []
    for system, baseline in config.TIER_COMPARISONS:
        assert [r["doc_number"] for r in runs[system]] == [r["doc_number"] for r in runs[baseline]]
        if not rows:  # an empty slice is reported with its n only
            out.append({"system": system, "baseline": baseline, "n": 0})
            continue
        c = paired_bootstrap(runs[system], runs[baseline], "rank", rows)
        if c["n"] < config.MIN_CI_QUERIES:
            c["ci95"] = None  # the protocol reports a small slice without an interval
        out.append({"system": system, "baseline": baseline, **c})
    return out


def compare(runs: dict) -> list[dict]:
    out = []
    for system, baseline in config.COMPARISONS:
        new, old = runs[system], runs[baseline]
        assert [r["doc_number"] for r in new] == [r["doc_number"] for r in old]
        same_cpc = [i for i, r in enumerate(new) if r["same_cpc_slice"]]
        for name, key, rows in (("overall", "rank", list(range(len(new)))),
                                ("same_cpc", "rank_same_cpc", same_cpc)):
            out.append({"system": system, "baseline": baseline, "slice": name,
                        **paired_bootstrap(new, old, key, rows)})
    return out


def own_rows(index: Index, doc: str, kinds: list[str]) -> np.ndarray:
    """Passage rows of one patent with the given kinds, in passage order."""
    own = np.flatnonzero(index.passage_patent == index.by_doc[doc])
    return own[np.isin(index.kinds[own], kinds)]


def passage_shares(index: Index, query: str, rows: np.ndarray) -> list[float]:
    """Per passage row: the share of the query's BM25 tokens found in that passage."""
    q_tokens = set(tokenize([query], index.lang)[0])
    return [len(q_tokens & set(t)) / max(len(q_tokens), 1)
            for t in tokenize([index.texts[i] for i in rows], index.lang)]


def overlap_shares(index: Index, queries: list[dict]) -> list[float]:
    """Per query: the best share of its BM25 tokens found in one own abstract or description passage."""
    return [max(passage_shares(index, q["text"], own_rows(index, q["doc_number"], config.EVAL_KINDS)))
            for q in queries]


def overlap_stats(index: Index, queries: list[dict]) -> dict:
    """Descriptive only: the distribution of overlap_shares."""
    s = np.array(overlap_shares(index, queries))
    return {"n": len(s), "median": round(float(np.median(s)), 4),
            "p10": round(float(np.percentile(s, 10)), 4),
            f"at_or_above_{config.OVERLAP_HIGH}": int((s >= config.OVERLAP_HIGH).sum())}


def md_table(header: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows])


def metric_cells(m: dict, keys: list[str]) -> list[str]:
    return [f"{m[key]:.3f}" if m["n"] else "n/a" for key in keys]


def comparison_cells(c: dict, delta: str = "delta_mrr@10") -> list[str]:
    """Delta, 95% CI (or "none" when the slice is too small for one), wins / losses / ties."""
    if not c["n"]:
        return ["n/a", "none", "n/a"]
    ci = "none" if c["ci95"] is None else f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
    return [f"{c[delta]:+.3f}", ci, f"{c['wins']} / {c['losses']} / {c['ties']}"]


def tables(systems: dict, comparisons: list[dict]) -> str:
    keys = ["hit@1", "hit@10", "hit@30", "mrr@10"]
    lines = md_table(["system", "slice", "n", "Hit@1", "Hit@10", "Hit@30", "MRR@10"],
                     [[system, name, m["n"], *metric_cells(m, keys)]
                      for system, slices in systems.items() for name, m in slices.items()])
    lines += [""] + md_table(["system", "baseline", "slice", "n", "ΔMRR@10", "95% CI", "wins / losses / ties"],
                             [[c["system"], c["baseline"], c["slice"], c["n"], *comparison_cells(c)]
                              for c in comparisons])
    return "\n".join(lines) + "\n"


def print_report(split: dict, stats: dict, overlap: dict) -> None:
    print(f"split: {split['groups']} groups, {split['groups_with_more_than_one_patent']} with more "
          f"than one patent; train {len(split['train'])}, test {len(split['test'])} patents")
    print(f"queries {stats['queries']} (headless {stats['headless']}); same-CPC slice "
          f"{stats['same_cpc_slice']}; longer than {stats['max_seq_length']} tokens: "
          f"{stats['longer_than_max_seq_length']} ({stats['share_longer']:.1%})")
    print(f"training pairs (first claim item, own title. abstract) in train split: {stats['train_pairs']}")
    print(f"word overlap (descriptive): {overlap}\n")


def prepare(corpus: str, check: bool) -> tuple[Index, dict]:
    """Build or reuse the base index, the fine-tuned model, and the ft index. Check mode never builds."""
    model_dir = config.ft_model_dir(corpus)
    base_ready = (config.index_dir(corpus, config.INDEX_NAME) / "manifest.json").exists()
    model_ready = (model_dir / "modules.json").exists()  # written last by model.save
    ft_ready = (config.index_dir(corpus, config.FT_INDEX_NAME) / "manifest.json").exists()
    if check and not (base_ready and model_ready and ft_ready):
        raise SystemExit(f"eval --check needs the cached base index, fine-tuned model and ft index "
                         f"for corpus '{corpus}'; run eval first")
    if not base_ready:
        build_index(corpus)
    base = Index.load(corpus)
    split = make_split(base.patents)
    if not model_ready:
        train(corpus, base, split["train"])
    if not (model_ready and ft_ready):
        build_index(corpus, config.FT_INDEX_NAME, str(model_dir))
    return base, split


def evaluate(corpus: str, check: bool) -> tuple[dict, dict, dict]:
    """Run every system on the test queries. Returns (eval.json content, per-query runs, split)."""
    base, split = prepare(corpus, check)
    indexes = {name: base if name == config.INDEX_NAME else Index.load(corpus, name)
               for name, _ in config.EVAL_SYSTEMS.values()}
    min_patents = config.corpus_settings(corpus)["same_cpc_min_patents"]
    queries = make_queries(base, split["test"], min_patents)
    runs = {system: run_system(indexes[index_name], rank, queries)
            for system, (index_name, rank) in config.EVAL_SYSTEMS.items()}
    bm25_miss = {r["doc_number"] for r in runs["bm25"]
                 if r["rank"] is None or r["rank"] > config.BM25_MISS_K}
    systems = {system: slice_metrics(rows, bm25_miss) for system, rows in runs.items()}
    comparisons = compare(runs)
    stats, overlap = query_stats(base, split, queries), overlap_stats(base, queries)
    print_report(split, stats, overlap)
    out = {"split": {k: v for k, v in split.items() if k not in ("train", "test")},
           "query_stats": stats, "overlap": overlap, "kinds": config.EVAL_KINDS,
           "same_cpc_min_patents": min_patents, "systems": systems,
           "comparisons": comparisons, "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES}
    return out, runs, split


def run_eval(corpus: str) -> None:
    start = time.perf_counter()
    out, runs, split = evaluate(corpus, check=False)
    out_dir = config.results_dir(corpus)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    (out_dir / "split.json").write_text(json.dumps(split, indent=2))
    for system, rows in runs.items():
        (out_dir / "runs" / f"{system}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out_dir / "eval.json").write_text(json.dumps(out, indent=2))
    (out_dir / "metrics.md").write_text(tables(out["systems"], out["comparisons"]))
    print(tables(out["systems"], out["comparisons"]))
    print(f"wrote {out_dir}: eval.json, metrics.md, split.json, runs/*.jsonl")
    print(f"total {time.perf_counter() - start:.1f}s")


def compare_metrics(stored: dict, new: dict, tolerance: float = config.CHECK_TOLERANCE) -> list[dict]:
    """Per system and slice: n must match exactly, each check metric must be within the tolerance."""
    rows = []
    for system in list(stored) + [s for s in new if s not in stored]:
        for name in config.CHECK_SLICES:
            old = stored.get(system, {}).get(name, {})
            cur = new.get(system, {}).get(name, {})
            ok = bool(old) and old.get("n") == cur.get("n")
            row = {"system": system, "slice": name, "n": (old.get("n"), cur.get("n"))}
            for metric in config.CHECK_METRICS:  # an empty slice has only n
                a, b = old.get(metric), cur.get(metric)
                row[metric] = (a, b)
                if a is not None or b is not None:
                    # Rounded so that stored 4-decimal values exactly one tolerance apart still pass.
                    ok = ok and a is not None and b is not None and round(abs(b - a), 6) <= tolerance
            rows.append({**row, "ok": ok})
    return rows


def rank_changes(stored: dict[str, dict], new: dict[str, list[dict]]) -> dict[str, int]:
    """Per system: queries whose overall target rank differs from the stored run."""
    return {system: sum(stored.get(system, {}).get(r["doc_number"]) != r["rank"] for r in rows)
            for system, rows in new.items()}


def check_table(rows: list[dict]) -> str:
    def metric_cell(old: float | None, new: float | None) -> str:
        if old is None and new is None:
            return "n/a"
        if old is None or new is None:
            return f"{old} -> {new}"
        return f"{old:.4f} -> {new:.4f} ({new - old:+.4f})"

    lines = ["| system | slice | n | " + " | ".join(config.CHECK_METRICS) + " | ok |",
             "|---|---|---|" + "---|" * len(config.CHECK_METRICS) + "---|"]
    for r in rows:
        n_old, n_new = r["n"]
        cells = [f"{n_old} -> {n_new}"] + [metric_cell(*r[m]) for m in config.CHECK_METRICS]
        lines.append(f"| {r['system']} | {r['slice']} | " + " | ".join(cells)
                     + f" | {'yes' if r['ok'] else 'NO'} |")
    return "\n".join(lines)


def check_eval(corpus: str) -> None:
    """Re-run the eval from cached artifacts and compare with the stored eval.json. Writes nothing."""
    stored_path = config.results_dir(corpus) / "eval.json"
    if not stored_path.exists():
        raise SystemExit(f"no stored results at {stored_path}; run eval first")
    stored = json.loads(stored_path.read_text())
    out, runs, _ = evaluate(corpus, check=True)
    rows = compare_metrics(stored["systems"], out["systems"])
    print(check_table(rows))
    changes = rank_changes(load_runs(corpus), runs)
    print("per-query overall rank changes vs stored runs (informational, not gated): "
          + ", ".join(f"{system} {n}" for system, n in changes.items()))
    failed = sum(not r["ok"] for r in rows)
    if failed:
        raise SystemExit(f"eval --check failed: {failed} of {len(rows)} rows differ by more than "
                         f"{config.CHECK_TOLERANCE} or in n")
    print(f"eval --check passed: {len(rows)} rows within {config.CHECK_TOLERANCE}")


def load_runs(corpus: str) -> dict[str, dict[str, int | None]]:
    runs = {}
    for system in config.EVAL_SYSTEMS:
        lines = (config.results_dir(corpus) / "runs" / f"{system}.jsonl").read_text().splitlines()
        runs[system] = {row["doc_number"]: row["rank"] for row in map(json.loads, lines)}
    return runs


def error_case(index: Index, query: dict, runs: dict, system: str, rank: str) -> list[str]:
    doc, chars = query["doc_number"], config.ERROR_TEXT_CHARS
    p = index.patents[index.by_doc[doc]]
    vector = encode(index.encoder, [query["text"]])[0]
    top = search_encoded(index, query["text"], vector, Filters(), rank, config.ERROR_TOP, config.EVAL_KINDS)
    lines = [f"Query (first claim item, headless={query['headless']}): "
             f"{query['text'][:config.ERROR_QUERY_CHARS]}", "", f"Target: {p.title}", "",
             f"Target abstract: {p.abstract[:chars]}", "", "| " + " | ".join(runs) + " |",
             "|" + "---|" * len(runs),
             "| " + " | ".join(str(r[doc] or "not scored") for r in runs.values()) + " |", "",
             f"Top {config.ERROR_TOP} retrieved by {system}:", ""]
    lines += [f"{r.rank}. {r.doc_number} {r.title} [{r.evidence_kind}: {r.evidence_ref}] "
              f"{r.evidence_text[:chars]}" for r in top]
    return lines + [""]


def write_error_cases(corpus: str) -> None:
    out_dir = config.results_dir(corpus)
    runs = load_runs(corpus)
    ft = Index.load(corpus, config.FT_INDEX_NAME)
    split = json.loads((out_dir / "split.json").read_text())
    min_patents = config.corpus_settings(corpus)["same_cpc_min_patents"]
    queries = {q["doc_number"]: q for q in make_queries(ft, split["test"], min_patents)}
    worst = len(ft.patents) + 1  # stand-in rank for a target that was never scored

    def rank(system: str, doc: str) -> int:
        return runs[system][doc] or worst

    docs = sorted(queries)  # stable sorts below then break ties by doc number
    misses = sorted(docs, key=lambda d: -rank("hybrid-ft", d))[: config.ERROR_MISSES]
    losses = [d for d in docs if rank("dense-ft", d) > rank("dense-base", d)]
    regressions = sorted(losses, key=lambda d: (rank("dense-base", d) - rank("dense-ft", d),
                         reciprocal(runs["dense-ft"][d]) - reciprocal(runs["dense-base"][d])))
    out = ["# Error cases", "",
           "Overall eval run: abstract and description passages of all 640 patents, no filters.",
           f"Hybrid-ft misses: the {config.ERROR_MISSES} largest hybrid-ft target ranks.",
           f"Dense-ft regressions: the {config.ERROR_REGRESSIONS} largest rank increases over dense-base, "
           "ties broken by reciprocal-rank loss, then doc number.", ""]
    for n, doc in enumerate(misses, start=1):
        out += [f"## {n}. hybrid-ft miss: {doc}", ""] + error_case(ft, queries[doc], runs, "hybrid-ft", "hybrid")
    for n, doc in enumerate(regressions[: config.ERROR_REGRESSIONS], start=len(misses) + 1):
        out += [f"## {n}. dense-ft regression vs dense-base: {doc}", ""]
        out += error_case(ft, queries[doc], runs, "dense-ft", "dense")
    (out_dir / "error_cases.md").write_text("\n".join(out))
    print(f"wrote {out_dir / 'error_cases.md'} ({len(misses)} misses, "
          f"{min(len(regressions), config.ERROR_REGRESSIONS)} of {len(regressions)} dense-ft regressions)")
