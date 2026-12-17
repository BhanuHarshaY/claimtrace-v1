"""PatentMatch ultra-balanced test split: pinned download, claims grouped with their X and A paragraphs."""
import csv
import hashlib
import json
import random
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from claimtrace import config
from claimtrace.index import sha256_file
from claimtrace.leakage import text_check
from claimtrace.manifest import fetch_dataset, verify_files

FETCH = "t2b --fetch"
DEPENDENT = re.compile(config.T2B_DEPENDENT_RE, re.IGNORECASE)


def short_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[: config.T2B_ID_CHARS]


def fetch_share_file(path: Path) -> None:
    """Download the zip from the project's public HiDrive share, with a share token (no account)."""
    try:
        token_request = urllib.request.Request(
            config.PM_TOKEN_URL, data=urllib.parse.urlencode({"id": config.PM_SHARE_ID}).encode())
        with urllib.request.urlopen(token_request, timeout=config.PM_DOWNLOAD_TIMEOUT) as response:
            token = json.load(response)["access_token"]
        url = f"{config.PM_FILE_URL}?{urllib.parse.urlencode({'path': '/' + config.PM_ZIP})}"
        file_request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(file_request, timeout=config.PM_DOWNLOAD_TIMEOUT) as response:
            data = response.read()
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as error:
        raise SystemExit(f"download from {config.PM_SHARE_URL} failed ({error!r}). Fallback: download "
                         f"{config.PM_ZIP} from {config.PM_PAGE} into {config.PM_DATA_DIR}, then run {FETCH} again")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def extract(zip_path: Path) -> Path:
    """Write the zip's only member, under its expected name, next to the zip."""
    with zipfile.ZipFile(zip_path) as archive:
        if archive.namelist() != [config.PM_TSV]:
            raise SystemExit(f"{zip_path.name} holds {archive.namelist()}, expected only {config.PM_TSV}")
        tsv = zip_path.parent / config.PM_TSV
        tsv.write_bytes(archive.read(config.PM_TSV))
    return tsv


def download_zip() -> dict:
    """The zip, kept only with the pinned sha256. A zip already on disk is not downloaded again."""
    path = config.PM_DATA_DIR / config.PM_ZIP
    if not path.is_file():
        print(f"downloading {config.PM_ZIP} from {config.PM_SHARE_URL}")
        fetch_share_file(path)
    sha = sha256_file(path)
    if sha != config.PM_ZIP_SHA256:
        path.unlink()
        raise SystemExit(f"{path.name}: sha256 {sha[:12]} is not the pinned {config.PM_ZIP_SHA256[:12]}; "
                         f"the file was deleted")
    extract(path)
    print(f"{config.PM_ZIP}: {path.stat().st_size} bytes, sha256 {sha[:12]} (pinned)")
    return {"zip": {"path": path.relative_to(config.ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha}}


def read_rows(tsv: Path) -> list[dict]:
    """The PM_COLUMNS of every row, keyed by meaning, with surrounding whitespace removed."""
    with tsv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        missing = [c for c in config.PM_COLUMNS.values() if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{tsv.name} lacks the columns {missing}")
        return [{key: row[column].strip() for key, column in config.PM_COLUMNS.items()} for row in reader]


def build(rows: list[dict]) -> tuple[list[dict], dict[str, str], dict]:
    """Claims grouped by (application, claim text), each with one X and one A paragraph ID; the paragraph
    corpus (ID -> text, sorted by ID); and the counts. Any row or claim the protocol does not cover stops."""
    unknown = Counter(r["label"] for r in rows if r["label"] not in config.PM_LABELS)
    if unknown:
        raise SystemExit(f"label values outside {sorted(config.PM_LABELS)}: {dict(unknown)}")
    empty = sum(not (r["claim"] and r["paragraph"]) for r in rows)
    if empty:
        raise SystemExit(f"{empty} rows have an empty claim or paragraph")
    groups = defaultdict(lambda: {"X": [], "A": []})
    for r in rows:
        groups[(r["application"], r["claim"])][config.PM_LABELS[r["label"]]].append(r["paragraph"])
    odd = sorted({app for (app, _), g in groups.items() if len(g["X"]) != 1 or len(g["A"]) != 1})
    if odd:
        raise SystemExit(f"claims without exactly one X and one A paragraph, in applications {odd}")
    texts = {r["paragraph"] for r in rows}
    paragraphs = {short_id(text): text for text in texts}
    claims = [{"id": f"{app}:{short_id(text)}", "application": app, "text": text, "x": short_id(g["X"][0]),
               "a": short_id(g["A"][0]), "dependent": DEPENDENT.search(text) is not None}
              for (app, text), g in groups.items()]
    if len(paragraphs) != len(texts) or len({c["id"] for c in claims}) != len(claims):
        raise SystemExit("two texts share an ID; raise T2B_ID_CHARS")
    labels = Counter(config.PM_LABELS[r["label"]] for r in rows)
    dates = sorted(datetime.strptime(r["date"], "%Y%m%d").date().isoformat() for r in rows)
    counts = {"rows_read": len(rows), "rows_x": labels["X"], "rows_a": labels["A"], "claims": len(claims),
              "applications": len({app for app, _ in groups}),
              "cited_documents": len({r["cited"] for r in rows}), "paragraphs": len(paragraphs),
              "claims_x_equals_a": sum(c["x"] == c["a"] for c in claims),
              "dependent_claims": sum(c["dependent"] for c in claims),
              "date_min": dates[0], "date_max": dates[-1]}
    return sorted(claims, key=lambda c: c["id"]), dict(sorted(paragraphs.items())), counts


def parse() -> tuple[list[dict], dict[str, str], dict]:
    return build(read_rows(extract(config.PM_DATA_DIR / config.PM_ZIP)))


def describe(files: dict, downloaded: str) -> dict:
    """The manifest body: source, files, label mapping, counts, leakage check and settings."""
    claims, _, counts = parse()
    tsv = config.PM_DATA_DIR / config.PM_TSV
    return {
        "dataset": config.PM_RESULTS.name,
        "sources": [{"name": config.PM_TITLE, "url": config.PM_PAGE, "share": config.PM_SHARE_URL,
                     "file": config.PM_ZIP, "licence": config.PM_LICENCE, "licence_url": config.PM_LICENCE_URL,
                     "licence_source": config.PM_LICENCE_SOURCE, "downloaded": downloaded}],
        "verified": "the zip's sha256 equals the pinned PM_ZIP_SHA256",
        "files": files,
        "extracted": {"path": tsv.relative_to(config.ROOT).as_posix(), "bytes": tsv.stat().st_size,
                      "sha256": sha256_file(tsv)},
        "labels": {**config.PM_LABELS, "source": config.PM_LABEL_SOURCE},
        "counts": counts,
        "notes": {"claims_x_equals_a": [c["id"] for c in claims if c["x"] == c["a"]],
                  "claims_x_equals_a_rule": "kept: equal scores give 0.5 credit in every system, so these "
                                            "claims cancel in paired comparisons (Amendment 4, D-047)"},
        "leakage": {"text": text_check({c["id"]: c["text"] for c in claims}, config.ENCODER_CORPUS),
                    "family_and_group_key": "not applicable: the file has no family data (protocol, T2b)"},
        "settings": {"columns": config.PM_COLUMNS, "id_chars": config.T2B_ID_CHARS,
                     "dependent_re": f"{config.T2B_DEPENDENT_RE} (case-insensitive)",
                     "leak_ngram": config.LEAK_NGRAM, "leak_min_share": config.LEAK_MIN_SHARE,
                     "leak_bin_width": config.LEAK_BIN_WIDTH, "leak_percentiles": config.LEAK_PERCENTILES},
    }


def label_check(claims: list[dict], paragraphs: dict[str, str]) -> None:
    """D-045: seeded claims with their label-1 (X) and label-0 (A) paragraphs, to read before any scoring."""
    for c in random.Random(config.SEED).sample(claims, config.T2B_LABEL_CHECK_CLAIMS):
        print(f"\n=== claim {c['id']}\n{c['text']}\n\n--- label 1 (X), paragraph {c['x']}\n{paragraphs[c['x']]}"
              f"\n\n--- label 0 (A), paragraph {c['a']}\n{paragraphs[c['a']]}")


def fetch() -> None:
    """Download and verify, write or verify the manifest, stop on leakage, then print the label check."""
    fetch_dataset(config.PM_MANIFEST, FETCH, download_zip, describe)
    manifest = json.loads(config.PM_MANIFEST.read_text())
    leak = manifest["leakage"]["text"]
    print(json.dumps({"counts": manifest["counts"], "highest_8gram_share": leak["highest_share"]}, indent=2))
    if leak["overlaps"]:
        raise SystemExit(f"leakage: {len(leak['overlaps'])} claims share at least {leak['min_share']} of their "
                         f"8-grams with one training text: {leak['overlaps']}. The build stops; decide and "
                         "record the decision under Amendments before any run")
    claims, paragraphs, _ = parse()
    label_check(claims, paragraphs)


def load() -> tuple[list[dict], dict[str, str], dict]:
    """Claims, paragraphs and manifest for the run. Stop unless the manifest comes from committed code,
    found no leakage, and its counts are those of the verified file."""
    verify_files(config.PM_MANIFEST, FETCH)
    manifest = json.loads(config.PM_MANIFEST.read_text())
    if manifest["code_commit"]["dirty"]:
        raise SystemExit(f"{config.PM_MANIFEST.name} records uncommitted code; commit, then run {FETCH} again")
    if manifest["leakage"]["text"]["overlaps"]:
        raise SystemExit(f"{config.PM_MANIFEST.name} lists leakage overlaps; T2b does not run")
    claims, paragraphs, counts = parse()
    if counts != manifest["counts"]:
        raise SystemExit(f"counts of the file differ from {config.PM_MANIFEST.name}")
    return claims, paragraphs, manifest
