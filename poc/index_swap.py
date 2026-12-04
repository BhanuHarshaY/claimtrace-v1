"""Part 2 proof of concept: versioned indexes, an atomic `current` pointer, and rollback."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import bm25s
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from claimtrace import config
from claimtrace.data import load_patents
from claimtrace.index import Index, build_passages, encode, load_model, model_ref, tokenize
from claimtrace.search import search_encoded

CORPUS = config.corpus_settings(config.DEFAULT_CORPUS)
POC = config.index_dir(config.DEFAULT_CORPUS, "poc")
CURRENT = POC / "current"
WEEKS = sorted(CORPUS["data_dir"].glob("patents_ipa*.json"))[:2]
QUERY = "reduce tire cavity noise with sound absorbers"


class Refused(Exception):
    pass


def build(version: str, n_weeks: int) -> None:
    folder = POC / version
    if folder.exists():
        raise Refused(f"{version} already exists; a version is never rebuilt in place")
    (folder / "data").mkdir(parents=True)
    for week in WEEKS[:n_weeks]:
        shutil.copy(week, folder / "data" / week.name)  # each version owns its data snapshot
    texts = build_passages(load_patents(folder / "data", quiet=True))[3]
    bm25 = bm25s.BM25()
    bm25.index(tokenize(texts, CORPUS["lang"]), show_progress=False)
    bm25.save(folder / "bm25")
    np.save(folder / "embeddings.npy", encode(load_model(config.MODEL_ID, config.MODEL_REVISION), texts))
    manifest = {"version": version, "model_id": config.MODEL_ID, "passages": len(texts),
                "weeks": [w.name for w in WEEKS[:n_weeks]]}
    # Written last: a folder without a manifest is an unfinished build and cannot be switched to.
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"built {version}: {manifest}")


def switch(version: str) -> None:
    if not (POC / version / "manifest.json").exists():
        raise Refused(f"{version} has no manifest")
    (POC / "current.tmp").write_text(version)
    os.replace(POC / "current.tmp", CURRENT)  # atomic: readers see the old name or the new one
    print(f"current -> {version}")


def search(query: str, model_id: str = config.MODEL_ID) -> None:
    version = CURRENT.read_text().strip()
    folder = POC / version
    manifest = json.loads((folder / "manifest.json").read_text())
    if model_id != manifest["model_id"]:
        raise Refused(f"query encoder {model_id} != {version} encoder {manifest['model_id']}")
    patents = load_patents(folder / "data", quiet=True)
    index = Index(patents, np.load(folder / "embeddings.npy"),
                  bm25s.BM25.load(folder / "bm25"), model_ref(manifest["model_id"]), CORPUS["lang"])
    print(f"search on {version} ({len(patents)} patents): {query!r}")
    for r in search_encoded(index, query, encode(index.encoder, [query])[0], k=3):
        print(f"  {r.rank}. {r.doc_number} {r.pub_date} {r.title[:60]}")


def demo() -> None:
    shutil.rmtree(POC, ignore_errors=True)
    steps = [("build v1 from week 1", build, "v1", 1), ("switch to v1", switch, "v1"),
             ("search", search, QUERY), ("build v2 from weeks 1-2 (v1 still serves)", build, "v2", 2),
             ("switch to v2", switch, "v2"), ("search", search, QUERY),
             ("search with another query encoder", search, QUERY, "sentence-transformers/all-mpnet-base-v2"),
             ("roll back to v1", switch, "v1"), ("search", search, QUERY)]
    for n, (name, fn, *args) in enumerate(steps, start=1):
        print(f"\n== step {n}: {name}")
        try:
            fn(*args)
        except Refused as err:
            print(f"REFUSED: {err}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["demo", "build", "switch", "search"])
    parser.add_argument("query", nargs="?")
    parser.add_argument("--version", help="build/switch: version name, e.g. v1")
    parser.add_argument("--weeks", type=int, default=2, help="build: number of weekly files")
    parser.add_argument("--model", default=config.MODEL_ID, help="search: query encoder id")
    a = parser.parse_args()
    try:
        {"demo": demo, "build": lambda: build(a.version, a.weeks), "switch": lambda: switch(a.version),
         "search": lambda: search(a.query, a.model)}[a.cmd]()
    except Refused as err:
        raise SystemExit(f"REFUSED: {err}")
