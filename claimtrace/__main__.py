"""CLI: python -m claimtrace build | search | bench | eval | errors | t1 | validate | t2b."""
import argparse
import json
import time
from dataclasses import asdict
from datetime import date

from claimtrace import config
from claimtrace.bench import run_bench
from claimtrace.evaluate import check_eval, run_eval, write_error_cases
from claimtrace.index import Index, build_index
from claimtrace.pab import fetch_validation_files
from claimtrace.validation import prepare, run_validate
from claimtrace.search import Filters, patent_mask, search
from claimtrace.patentmatch import fetch as fetch_patentmatch
from claimtrace.t1 import run_t1
from claimtrace.t2b import run_t2b


def parse_args() -> argparse.Namespace:
    corpus = argparse.ArgumentParser(add_help=False)
    corpus.add_argument("--corpus", choices=list(config.CORPORA), default=config.DEFAULT_CORPUS)
    parser = argparse.ArgumentParser(prog="claimtrace")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", parents=[corpus], help="build index/<corpus>/base from the corpus data")
    sub.add_parser("bench", parents=[corpus],
                   help="time pre-filter vs post-filter hybrid search; writes results/<corpus>/bench.json")
    e = sub.add_parser("eval", parents=[corpus],
                       help="Part 3 evaluation; writes results/<corpus>/eval.json, split.json, runs/")
    e.add_argument("--check", action="store_true",
                   help="re-run from cached models and indexes, compare with the stored eval.json, write nothing")
    sub.add_parser("errors", parents=[corpus], help="write results/<corpus>/error_cases.md from the eval runs")
    sub.add_parser("t1", parents=[corpus], help="T1 stress tests (word-overlap quartiles, masked evidence) on the "
                                                "eval test queries; writes results/<corpus>/t1/ once, from committed code")
    about = ("T2 label validation against Patent Center; never builds anything. Without a flag: score the "
             "filled worksheets, write results/pab_b60/validation.json, print PASS, FAIL or CHECK 10 MORE")
    v = sub.add_parser("validate", help=about, description=about)
    step = v.add_mutually_exclusive_group()
    step.add_argument("--fetch", action="store_true",
                      help="download the validation files at the pinned revision and write or verify the manifest; "
                           "a manifest of uncommitted code is replaced once the code is committed")
    step.add_argument("--sample", action="store_true",
                      help="draw the seeded list of 20 queries and write the round-1 worksheet")
    about = ("T2b on PatentMatch (X vs A paragraph for the same claim). Without a flag: run the five systems "
             "once, from committed code; writes results/patentmatch_ub/")
    t2b = sub.add_parser("t2b", help=about, description=about)
    t2b.add_argument("--fetch", action="store_true",
                     help="download the test zip (pinned sha256), write or verify the manifest with the leakage "
                          "check, and print the label check; scores nothing")
    s = sub.add_parser("search", parents=[corpus],
                       help="search with a text query or a patent's first claim item")
    s.add_argument("query", nargs="?")
    s.add_argument("--patent", help="doc number; query = its first non-cancelled claim item")
    s.add_argument("--cpc", action="append", default=[], help="CPC prefix, repeatable")
    s.add_argument("--kw", action="append", default=[], help="keyword in title or abstract, repeatable")
    s.add_argument("--kw-mode", choices=["all", "any"], default="all")
    s.add_argument("--title", help="exact title, case- and whitespace-insensitive")
    cutoff = s.add_mutually_exclusive_group()
    cutoff.add_argument("--before", type=date.fromisoformat, help="published before YYYY-MM-DD")
    cutoff.add_argument("--no-cutoff", action="store_true", help="--patent mode: no default cutoff")
    s.add_argument("--rank", choices=["hybrid", "dense", "bm25"], default="hybrid")
    s.add_argument("--k", type=int, default=config.DEFAULT_K)
    s.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.cmd == "search" and (args.query is None) == (args.patent is None):
        parser.error("give either a query or --patent")
    return args


def run_search(args: argparse.Namespace) -> None:
    index = Index.load(args.corpus)
    filters = Filters(args.cpc, args.kw, args.kw_mode, args.title, args.before)
    query, exclude = args.query, None
    if args.patent:
        if args.patent not in index.by_doc:
            raise SystemExit(f"unknown doc number {args.patent}")
        patent = index.patents[index.by_doc[args.patent]]
        if not patent.claims:
            raise SystemExit(f"{args.patent} has no claim items")
        query, exclude = patent.claims[0].text, patent.doc_number
        if not args.no_cutoff and args.before is None:
            filters.before = patent.pub_date
    if args.rank != "bm25":
        index.encoder  # load the model outside the timed search

    start = time.perf_counter()
    results = search(index, query, filters, args.rank, args.k, exclude_doc=exclude)
    elapsed_ms = (time.perf_counter() - start) * 1000
    allowed = int(patent_mask(index.patents, filters).sum()) - (exclude is not None)

    if args.json:
        print(json.dumps({"query": query, "filters": asdict(filters), "rank": args.rank,
                          "exclude_doc": exclude, "allowed_patents": allowed,
                          "results": [asdict(r) for r in results]}, indent=2, default=str))
        return
    print(f"query: {query[:config.EVIDENCE_CHARS]}")
    print(f"filters: {json.dumps(asdict(filters), default=str)}  exclude: {exclude}")
    print(f"rank {args.rank}  allowed patents {allowed}  search {elapsed_ms:.1f} ms\n")
    for r in results:
        print(f"{r.rank:>2}. {r.doc_number}  {r.pub_date}  {r.cpc}  score {r.score:.4f}  {r.title}")
        print(f"    [{r.evidence_kind}: {r.evidence_ref}] {r.evidence_text[:config.EVIDENCE_CHARS]}\n")


def main() -> None:
    args = parse_args()
    if args.cmd == "build":
        build_index(args.corpus)
    elif args.cmd == "bench":
        run_bench(args.corpus)
    elif args.cmd == "eval" and args.check:
        check_eval(args.corpus)
    elif args.cmd == "eval":
        run_eval(args.corpus)
    elif args.cmd == "errors":
        write_error_cases(args.corpus)
    elif args.cmd == "t1":
        run_t1(args.corpus)
    elif args.cmd == "t2b" and args.fetch:
        fetch_patentmatch()
    elif args.cmd == "t2b":
        run_t2b()
    elif args.cmd == "validate" and args.fetch:
        fetch_validation_files()
    elif args.cmd == "validate" and args.sample:
        prepare()
    elif args.cmd == "validate":
        run_validate()
    else:
        run_search(args)


if __name__ == "__main__":
    main()
