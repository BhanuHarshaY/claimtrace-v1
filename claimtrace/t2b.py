"""T2b: does a system score a claim's X (novelty-destroying) paragraph above its A (background) paragraph?"""
import time

import bm25s
import numpy as np

from claimtrace import config
from claimtrace.data import Patent
from claimtrace.evaluate import bootstrap_ci, comparison_cells, md_table, metric_cells, metrics, passage_shares
from claimtrace.index import Index, encode, index_identity, load_verified, sha256_file, tokenize
from claimtrace.manifest import require_clean, write_json, write_jsonl
from claimtrace.patentmatch import load
from claimtrace.search import search_encoded

MRR = f"mrr@{config.MRR_K}"
X_KEYS = [f"hit@{k}" for k in config.T2B_HIT_KS] + [MRR]
SLICES = {  # predeclared T2b slices: name -> claim filter
    "lexical_trap": lambda c: c["lexical_trap"],
    "dependent": lambda c: c["dependent"],
    "independent": lambda c: not c["dependent"],  # "against the rest"
}


def paragraph_bm25(paragraphs: dict[str, str]) -> bm25s.BM25:
    bm25 = bm25s.BM25()
    bm25.index(tokenize(list(paragraphs.values()), config.PM_LANG), show_progress=False)
    return bm25


def paragraph_index(paragraphs: dict[str, str], bm25: bm25s.BM25, model, ref: dict) -> Index:
    """Each paragraph as a one-paragraph document without a date (D-041), so search_encoded ranks it like T0."""
    docs = [Patent(pid, "", "", [text], [], "", None) for pid, text in paragraphs.items()]
    index = Index(docs, encode(model, list(paragraphs.values())), bm25, ref, config.PM_LANG)
    assert index.texts == list(paragraphs.values())  # one passage per document, in paragraph order
    return index


def mark_lexical_traps(index: Index, claims: list[dict]) -> None:
    """Per claim: overlap of its X and A paragraph (the T1 share), and whether A's is at least X's."""
    for c in claims:
        c["overlap_x"], c["overlap_a"] = passage_shares(index, c["text"], [index.by_doc[c["x"]], index.by_doc[c["a"]]])
        c["lexical_trap"] = c["overlap_a"] >= c["overlap_x"]


def pairwise(x: float, a: float) -> float:
    """Credit for one claim: 1 if X scores above A, 0.5 for equal scores, 0 otherwise. An unscored paragraph
    has score -inf, so it ranks last, and two unscored paragraphs tie (D-040)."""
    if x > a:
        return 1.0
    return 0.5 if x == a else 0.0


def run_system(index: Index, rank: str, claims: list[dict], model) -> list[dict]:
    """Per claim: the ranks of its X and A paragraphs among all paragraphs, and its pairwise credit."""
    texts = [c["text"] for c in claims]
    vectors = [None] * len(claims) if rank == "bm25" else encode(model, texts)
    rows = []
    for c, vector in zip(claims, vectors):
        found = {r.doc_number: r for r in search_encoded(index, c["text"], vector, None, rank, len(index.patents))}
        x, a = found.get(c["x"]), found.get(c["a"])
        rows.append({"claim": c["id"], "x_rank": x.rank if x else None, "a_rank": a.rank if a else None,
                     "pairwise": pairwise(x.score if x else -np.inf, a.score if a else -np.inf)})
    return rows


def summary(rows: list[dict], idx: list[int]) -> dict:
    """Pairwise accuracy, Recall@k of the X paragraph (equal to Hit@k: one X per claim) and MRR@10."""
    if not idx:
        return {"n": 0}
    return {"pairwise_accuracy": round(float(np.mean([rows[i]["pairwise"] for i in idx])), 4),
            **metrics([rows[i]["x_rank"] for i in idx], config.T2B_HIT_KS)}


def versus_chance(low: float, high: float) -> str:
    """D-040: above or below chance only if the 95% interval excludes 0.5."""
    if low > config.T2B_CHANCE:
        return "above"
    return "below" if high < config.T2B_CHANCE else "inconclusive"


def compare_pairwise(runs: dict[str, list[dict]], groups: np.ndarray) -> list[dict]:
    """The four comparisons on pairwise accuracy, paired per claim; the bootstrap resamples applications."""
    out = []
    for system, baseline in config.TIER_COMPARISONS:
        assert [r["claim"] for r in runs[system]] == [r["claim"] for r in runs[baseline]]
        diff = np.array([r["pairwise"] for r in runs[system]]) - np.array([r["pairwise"] for r in runs[baseline]])
        low, high = bootstrap_ci(diff, groups)
        out.append({"system": system, "baseline": baseline, "n": len(diff), "applications": len(set(groups)),
                    "delta_accuracy": round(float(diff.mean()), 4), "ci95": [round(low, 4), round(high, 4)],
                    "excludes_zero": low > 0 or high < 0,
                    "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()), "ties": int((diff == 0).sum())})
    return out


def evaluate(claims: list[dict], runs: dict[str, list[dict]]) -> dict:
    """Overall metrics with the chance interval, the predeclared slices, and the four comparisons."""
    groups = np.array([c["application"] for c in claims])
    slices = {name: [i for i, c in enumerate(claims) if keep(c)] for name, keep in SLICES.items()}
    systems = {}
    for system, rows in runs.items():
        low, high = bootstrap_ci(np.array([r["pairwise"] for r in rows]), groups)
        overall = {**summary(rows, list(range(len(rows)))), "ci95": [round(low, 4), round(high, 4)],
                   "vs_chance": versus_chance(low, high)}
        systems[system] = {"overall": overall, **{name: summary(rows, idx) for name, idx in slices.items()}}
    return {"systems": systems, "comparisons": compare_pairwise(runs, groups)}


def tables(result: dict) -> str:
    c, systems = result["counts"], result["systems"]
    lines = ["### Data", ""] + md_table(
        ["claims", "applications", "paragraphs", "dependent claims", "lexical-trap claims"],
        [[c["claims"], c["applications"], c["paragraphs"], c["dependent_claims"], c["lexical_trap_claims"]]])
    overall = []
    for system, slices in systems.items():
        m = slices["overall"]
        overall.append([system, m["n"], f"{m['pairwise_accuracy']:.3f}", f"[{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]",
                        m["vs_chance"], *metric_cells(m, X_KEYS)])
    lines += ["", f"### Pairwise accuracy: X paragraph scored above A paragraph (chance {config.T2B_CHANCE})", ""]
    lines += md_table(["system", "n", "pairwise accuracy", "95% CI (applications)", "vs chance",
                       "Recall@10 (X)", "Recall@30 (X)", "Recall@100 (X)", "MRR@10 (X)"], overall)
    lines += ["", "### Slices (counts and metrics only, no intervals or comparisons)", ""]
    lines += md_table(["slice", "system", "n", "pairwise accuracy", "Recall@10 (X)", "Recall@30 (X)",
                       "Recall@100 (X)", "MRR@10 (X)"],
                      [[name, system, slices[name]["n"], *metric_cells(slices[name], ["pairwise_accuracy"] + X_KEYS)]
                       for name in SLICES for system, slices in systems.items()])
    comparisons = []
    for x in result["comparisons"]:
        delta, ci, wins_losses_ties = comparison_cells(x, "delta_accuracy")
        comparisons.append([x["system"], x["baseline"], x["n"], x["applications"], delta, ci,
                            "yes" if x["excludes_zero"] else "no", wins_losses_ties])
    lines += ["", "### Comparisons on pairwise accuracy (paired per claim, bootstrap over applications)", ""]
    lines += md_table(["system", "baseline", "claims", "applications", "Δ accuracy", "95% CI", "CI excludes 0",
                       "wins / losses / ties"], comparisons)
    return "\n".join(lines) + "\n"


def run_t2b() -> None:
    record = require_clean()
    out_dir = config.PM_RESULTS
    if (out_dir / "t2b.json").exists():
        raise SystemExit(f"{out_dir / 't2b.json'} exists and the T2b test file runs once. To re-run after a bug, "
                         "delete t2b.json, metrics.md, claims.jsonl and runs/, and list the bug, the fix and the "
                         "old numbers under Amendments")
    start = time.perf_counter()
    claims, paragraphs, manifest = load()
    encoders = {name: index_identity(config.ENCODER_CORPUS, name) for name in (config.INDEX_NAME, config.FT_INDEX_NAME)}
    models = {name: load_verified(identity["model"]) for name, identity in encoders.items()}
    bm25 = paragraph_bm25(paragraphs)
    indexes = {name: paragraph_index(paragraphs, bm25, models[name], encoders[name]["model"]) for name in models}
    mark_lexical_traps(indexes[config.INDEX_NAME], claims)
    runs = {}
    for system, (index_name, rank) in config.EVAL_SYSTEMS.items():
        t = time.perf_counter()
        runs[system] = run_system(indexes[index_name], rank, claims, models[index_name])
        print(f"{system}: {time.perf_counter() - t:.1f}s")
    model = models[config.INDEX_NAME]
    result = {
        "counts": {**manifest["counts"], "lexical_trap_claims": sum(c["lexical_trap"] for c in claims)},
        **evaluate(claims, runs),
        "settings": {"hit_ks": config.T2B_HIT_KS, "mrr_k": config.MRR_K, "chance": config.T2B_CHANCE,
                     "rrf_k": config.RRF_K, "comparisons": config.TIER_COMPARISONS,
                     "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES, "bootstrap_unit": "application",
                     "seed": config.SEED, "bm25_lang": config.PM_LANG, "batch_size": config.BATCH_SIZE,
                     "max_seq_length": model.max_seq_length, "device": str(model.device), "l2_normalized": True},
        "encoders": encoders,
        "dataset_manifest_sha256": sha256_file(config.PM_MANIFEST),
        **record,
    }
    write_jsonl(out_dir / "claims.jsonl", [
        {key: c[key] for key in ("id", "application", "x", "a", "dependent", "lexical_trap")}
        | {"overlap_x": round(c["overlap_x"], 4), "overlap_a": round(c["overlap_a"], 4)} for c in claims])
    for system, rows in runs.items():
        write_jsonl(out_dir / "runs" / f"{system}.jsonl", rows)
    write_json(out_dir / "t2b.json", result)
    (out_dir / "metrics.md").write_text(tables(result))
    print(tables(result))
    print(f"wrote {out_dir.relative_to(config.ROOT)}/metrics.md  total {time.perf_counter() - start:.1f}s")
