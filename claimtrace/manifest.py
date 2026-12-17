"""Results files and dataset manifests, with their provenance: command, code commit, time."""
import json
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from claimtrace import config
from claimtrace.index import sha256_file


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def provenance() -> dict:
    dirty = bool(git("status", "--porcelain", "--", *config.CODE_PATHS))
    return {"command": " ".join(["python -m claimtrace", *sys.argv[1:]]),
            "code_commit": {"commit": git("rev-parse", "HEAD"), "dirty": dirty,
                            "paths_checked": list(config.CODE_PATHS)},
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def require_clean() -> dict:
    """Provenance for a results file; stop if the code that produces results is uncommitted."""
    record = provenance()
    if record["code_commit"]["dirty"]:
        raise SystemExit(f"uncommitted changes in {' or '.join(config.CODE_PATHS)}; "
                         "results must come from a clean commit, so commit first")
    return record


def write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")
    print(f"wrote {path.relative_to(config.ROOT)}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"wrote {path.relative_to(config.ROOT)}")


def on_disk(entry: dict) -> bool:
    path = config.ROOT / entry["path"]
    return path.is_file() and sha256_file(path) == entry["sha256"]


def verify_files(manifest: Path, fetch: str) -> dict[str, Path]:
    """Paths of a dataset's raw files; stop if one is missing or differs from its manifest."""
    if not manifest.exists():
        raise SystemExit(f"no {manifest}; run: python -m claimtrace {fetch}")
    paths = {}
    for name, entry in json.loads(manifest.read_text())["files"].items():
        path = config.ROOT / entry["path"]
        if not path.is_file():
            raise SystemExit(f"missing {path}; run: python -m claimtrace {fetch}")
        if sha256_file(path) != entry["sha256"]:
            raise SystemExit(f"{path} differs from the sha256 in {manifest}")
        paths[name] = path
    return paths


def fetch_dataset(manifest: Path, fetch: str, download: Callable[[], dict],
                  describe: Callable[[dict, str], dict]) -> None:
    """Download, then write the dataset manifest. A manifest of committed code is never rewritten; one of
    uncommitted code is replaced once the code is committed (D-039).

    `download()` returns the raw files' entries; `describe(files, downloaded)` returns the manifest body.
    """
    old = json.loads(manifest.read_text()) if manifest.exists() else None
    # Checked before any download: if every file is already on disk with the recorded sha256,
    # nothing is downloaded and the bytes are the ones fetched on the recorded date.
    kept = old is not None and all(on_disk(entry) for entry in old["files"].values())
    files = download()
    record = provenance()
    today = datetime.now(timezone.utc).date().isoformat()
    downloaded = old["sources"][0]["downloaded"] if kept else today
    if old is not None:
        verify_files(manifest, fetch)
        was, now = old["code_commit"], record["code_commit"]
        if not was["dirty"]:
            print(f"{manifest} exists and the files match it; nothing written")
            return
        if now["dirty"]:
            print(f"{manifest} records uncommitted code and the code is still uncommitted; "
                  f"commit {' and '.join(config.CODE_PATHS)}, then run {fetch} again; nothing written")
            return
        print(f"replacing {manifest}: commit {was['commit'][:7]} (dirty: true) "
              f"-> {now['commit'][:7]} (dirty: false); downloaded {downloaded}")
    write_json(manifest, {**describe(files, downloaded), **record})
