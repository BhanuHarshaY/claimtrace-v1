"""Load patents, apply the missing-data policy, parse claim items."""
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from claimtrace import config

CLAIM_NUM = re.compile(config.CLAIM_NUM_RE)
CANCELLED = re.compile(config.CANCELLED_RE, re.IGNORECASE)
CLAIM_REF = re.compile(config.CLAIM_REF_RE)
FILE_DATE = re.compile(r"patents_ipa(\d{6})\.json")


@dataclass
class Claim:
    num: int | None
    text: str
    dependent: bool | None
    headless: bool


@dataclass
class Patent:
    doc_number: str
    title: str
    abstract: str
    paragraphs: list[str]
    claims: list[Claim]
    cpc: str
    pub_date: date | None  # None for documents without a date, e.g. T2b paragraphs (D-041)
    flags: list[str] = field(default_factory=list)


def parse_claims(items: list[str]) -> list[Claim]:
    """Number and dependency only for numbered items; headless items stay as they are."""
    claims = []
    for item in items:
        text = item.strip()
        if not text or CANCELLED.match(text):
            continue
        m = CLAIM_NUM.match(text)
        if m is None:
            claims.append(Claim(None, text, None, True))
            continue
        body = text[m.end():]
        dependent = CLAIM_REF.search(body[: config.DEP_WINDOW]) is not None
        claims.append(Claim(int(m.group(1)), body, dependent, False))
    return claims


def pub_date_from_filename(name: str) -> date:
    yymmdd = FILE_DATE.fullmatch(name).group(1)
    return date(2000 + int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:]))


def normalize_title(title: str) -> str:
    return " ".join(title.lower().split())


def to_patent(raw: dict, pub_date: date) -> Patent | None:
    """Return None when the patent fails the keep rule: a document number and any text."""
    doc = (raw.get("doc_number") or "").strip()
    title = (raw.get("title") or "").strip()
    abstract = (raw.get("abstract") or "").strip()
    paragraphs = [p.strip() for p in raw.get("detailed_description") or [] if p.strip()]
    claims = parse_claims(raw.get("claims") or [])
    cpc = (raw.get("classification") or "").strip().upper()
    if not doc or not (title or abstract or paragraphs or claims):
        return None
    fields = {"title": title, "abstract": abstract, "description": paragraphs,
              "claims": claims, "cpc": cpc}
    flags = [f"no_{name}" for name, value in fields.items() if not value]
    if any(c.headless for c in claims):
        flags.append("headless_claims")
    return Patent(doc, title, abstract, paragraphs, claims, cpc, pub_date, flags)


def data_files(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("patents_ipa*.json"))
    if not files:
        raise FileNotFoundError(f"no patents_ipa*.json files in {data_dir}")
    return files


def load_patents(data_dir: Path, quiet: bool = False) -> list[Patent]:
    files = data_files(data_dir)
    patents, dropped = [], 0
    for path in files:
        pub_date = pub_date_from_filename(path.name)
        for raw in json.loads(path.read_text()):
            patent = to_patent(raw, pub_date)
            if patent is None:
                dropped += 1
            else:
                patents.append(patent)
    if not quiet:
        flags = Counter(f for p in patents for f in p.flags)
        print(f"files {len(files)}  kept {len(patents)}  dropped {dropped}")
        print("flagged:", dict(sorted(flags.items())) or "none")
    return patents


def data_hash(data_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in data_files(data_dir):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
