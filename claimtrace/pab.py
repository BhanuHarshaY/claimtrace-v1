"""prior-art-bench-v1: pinned download, file checks, T2 queries and the validation sample."""
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from claimtrace import config
from claimtrace.data import CANCELLED
from claimtrace.index import sha256_file

QUERY_COLUMNS = ["query_id", "source", "split", "family_id", "publication_number", "app_number",
                 "priority_date", "cpc_printed", "cpc_current", "claims"]
QREL_COLUMNS = ["query_id", "family_id", "category", "rel_claims", "keep", "date_ok",
                "family_earliest_publication_date"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def provenance() -> dict:
    """Command, code commit and time, for every file this module writes to results/."""
    dirty = bool(git("status", "--porcelain", "--", *config.CODE_PATHS))
    return {"command": " ".join(["python -m claimtrace", *sys.argv[1:]]),
            "code_commit": {"commit": git("rev-parse", "HEAD"), "dirty": dirty,
                            "paths_checked": list(config.CODE_PATHS)},
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def fetch_validation_files() -> None:
    """Download at the pinned revision and write the manifest. Replace it only if it records uncommitted code."""
    old = json.loads(config.PAB_MANIFEST.read_text()) if config.PAB_MANIFEST.exists() else None
    # Checked before any download: if every file is already on disk with the recorded sha256,
    # nothing is downloaded and the bytes are the ones fetched on the recorded date.
    kept = old is not None and all(on_disk(entry) for entry in old["files"].values())
    files = download_files()
    record = provenance()
    today = datetime.now(timezone.utc).date().isoformat()
    downloaded = old["sources"][0]["downloaded"] if kept else today
    if old is not None:
        verify_files()
        was, now = old["code_commit"], record["code_commit"]
        if not was["dirty"]:
            print(f"{config.PAB_MANIFEST} exists and the files match it; nothing written")
            return
        if now["dirty"]:
            print(f"{config.PAB_MANIFEST} records uncommitted code and the code is still uncommitted; "
                  f"commit {' and '.join(config.CODE_PATHS)}, then run --fetch again; nothing written")
            return
        print(f"replacing {config.PAB_MANIFEST}: commit {was['commit'][:7]} (dirty: true) "
              f"-> {now['commit'][:7]} (dirty: false); downloaded {downloaded}")
    write_json(config.PAB_MANIFEST, {
        "dataset": config.PAB_NAME,
        "sources": [{"name": config.PAB_NAME, "url": f"https://huggingface.co/datasets/{config.PAB_REPO}",
                     "revision": config.PAB_REVISION, "licence": config.PAB_LICENCE,
                     "licence_url": config.PAB_LICENCE_URL, "downloaded": downloaded}],
        "verified": "each file's sha256 and size equal the Hub's LFS metadata at the pinned revision",
        "files": files,
        **record,
    })


def on_disk(entry: dict) -> bool:
    path = config.ROOT / entry["path"]
    return path.is_file() and sha256_file(path) == entry["sha256"]


def download_files() -> dict:
    """Each validation file at the pinned revision, checked against the Hub's LFS sha256 and size."""
    remote = config.PAB_VALIDATION_FILES
    hub = {f.path: f for f in HfApi().get_paths_info(config.PAB_REPO, list(remote.values()),
                                                     repo_type="dataset", revision=config.PAB_REVISION)}
    files = {}
    for name, repo_file in remote.items():
        path = Path(hf_hub_download(config.PAB_REPO, repo_file, repo_type="dataset",
                                    revision=config.PAB_REVISION, local_dir=config.PAB_DATA_DIR))
        sha, size = sha256_file(path), path.stat().st_size
        if sha != hub[repo_file].lfs.sha256 or size != hub[repo_file].size:
            raise SystemExit(f"{path}: sha256 {sha[:12]} / {size} bytes differ from the Hub at "
                             f"{config.PAB_REVISION[:8]}; delete the file and fetch again")
        files[name] = {"path": path.relative_to(config.ROOT).as_posix(), "repo_file": repo_file,
                       "bytes": size, "sha256": sha, "rows": pq.ParquetFile(path).metadata.num_rows}
        print(f"{repo_file}: {size / 2**20:.1f} MiB, {files[name]['rows']} rows, sha256 {sha[:12]}")
    return files


def verify_files() -> dict[str, Path]:
    """Paths of the validation files; stop if one is missing or differs from the committed manifest."""
    if not config.PAB_MANIFEST.exists():
        raise SystemExit(f"no {config.PAB_MANIFEST}; run: python -m claimtrace validate --fetch")
    manifest = json.loads(config.PAB_MANIFEST.read_text())
    paths = {}
    for name, entry in manifest["files"].items():
        path = config.ROOT / entry["path"]
        if not path.is_file():
            raise SystemExit(f"missing {path}; run: python -m claimtrace validate --fetch")
        if sha256_file(path) != entry["sha256"]:
            raise SystemExit(f"{path} differs from the sha256 in {config.PAB_MANIFEST}")
        paths[name] = path
    return paths


def write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")
    print(f"wrote {path.relative_to(config.ROOT)}")


def read_table(path: Path, columns: list[str], filters: list | None = None) -> list[dict]:
    return pq.read_table(path, columns=columns, filters=filters).to_pylist()


def to_date(yyyymmdd: int) -> date:
    return datetime.strptime(str(yyyymmdd), "%Y%m%d").date()


def rel_claims(value: str | None) -> list[list[int]]:
    """Claim lists of a label, e.g. '1,15|9' -> [[1, 15], [9]]. The '|' is undocumented (Amendment 1)."""
    return [[int(n) for n in part.split(",")] for part in value.split("|")] if value else []


def claim_one(query: dict) -> str | None:
    texts = [c["text"] for c in query["claims"] if c["num"] == config.T2_CLAIM and c["text"].strip()]
    return texts[0] if texts else None


def is_b60(query: dict) -> bool:
    codes = (query["cpc_current"] or []) + (query["cpc_printed"] or [])
    return any(code.startswith(config.T2_CPC_PREFIX) for code in codes)


def flagged_claim1(label: dict) -> bool:
    """The benchmark's own flags, and claim 1 among the claims the label was applied against."""
    return label["keep"] and label["date_ok"] and any(config.T2_CLAIM in part for part in rel_claims(label["rel_claims"]))


def passes_recheck(query: dict, label: dict) -> bool:
    """The protocol's own date and family rules, checked again after the benchmark's date_ok."""
    return (label["family_earliest_publication_date"] < query["priority_date"]
            and label["family_id"] != query["family_id"])


def t2_queries(queries: list[dict], qrels: list[dict]) -> tuple[list[dict], dict]:
    """Protocol query rules 1 to 4 in order; each kept query gets its claim-1 labels under 'labels'."""
    labels_of = defaultdict(list)
    for label in qrels:
        labels_of[label["query_id"]].append(label)
    counts = {"queries_read": len(queries)}
    kept = [q for q in queries if q["source"] == config.T2_SOURCE]
    counts["rule1_office_action"] = len(kept)
    kept = [q for q in kept if is_b60(q)]
    counts["rule2_b60"] = len(kept)
    kept = [q for q in kept if claim_one(q) is not None]
    counts["rule3_claim1"] = len(kept)
    cancelled = [q["query_id"] for q in kept if CANCELLED.match(claim_one(q))]
    if cancelled:
        raise SystemExit(f"claim 1 is cancelled in {cancelled}; the protocol does not cover this case")
    failing = 0
    for q in kept:
        flagged = [label for label in labels_of[q["query_id"]] if flagged_claim1(label)]
        q["labels"] = [label for label in flagged if passes_recheck(q, label)]
        failing += len(flagged) - len(q["labels"])
    kept = [q for q in kept if q["labels"]]
    counts["rule4_claim1_label"] = len(kept)
    counts["claim1_labels"] = sum(len(q["labels"]) for q in kept)
    counts["flagged_labels_failing_recheck"] = failing
    counts["claim1_labels_with_claim1_outside_first_part"] = sum(
        config.T2_CLAIM not in rel_claims(label["rel_claims"])[0] for q in kept for label in q["labels"])
    return kept, counts


def sample_validation(query_ids: list[str]) -> list[str]:
    """The ordered validation list: uniform without replacement, seed 13, independent of input order."""
    return random.Random(config.SEED).sample(sorted(query_ids), config.VALIDATION_LIST_SIZE)


def validation_sample() -> tuple[list[dict], dict, dict[int, list[str]]]:
    """From the verified raw files: the 20 queries in list order, the rule counts, and label family members."""
    paths = verify_files()
    frame, counts = t2_queries(read_table(paths["queries"], QUERY_COLUMNS),
                               read_table(paths["qrels"], QREL_COLUMNS))
    by_id = {q["query_id"]: q for q in frame}
    chosen = [by_id[query_id] for query_id in sample_validation(list(by_id))]
    families = sorted({label["family_id"] for q in chosen for label in q["labels"]})
    members = defaultdict(list)
    for row in read_table(paths["cpc_members"], ["family_id", "doc_id"], [("family_id", "in", families)]):
        members[row["family_id"]].append(row["doc_id"])
    missing = set(families) - set(members)
    if missing:
        raise SystemExit(f"label families with no member in cpc-members: {sorted(missing)}")
    return chosen, counts, {family: sorted(docs) for family, docs in members.items()}
