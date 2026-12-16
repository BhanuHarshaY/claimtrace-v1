"""Results files and their provenance: command, code commit, time."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from claimtrace import config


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
