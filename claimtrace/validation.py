"""T2 validation: worksheets for the Patent Center check, then label precision, recall and X/Y agreement."""
import csv
import json
import math
import re
from collections import Counter
from datetime import date
from fractions import Fraction
from pathlib import Path

from claimtrace import config
from claimtrace.index import sha256_file
from claimtrace.manifest import provenance, write_json
from claimtrace.pab import to_date, validation_sample

PREFILLED = ["round", "rank", "query_id", "app_number", "publication_number", "priority_date",
             "label_family_id", "label_category", "family_members"]
TO_FILL = ["oa_type", "oa_date", "on_pto892", "applied_claim1", "recorded_number", "basis", "alone", "notes"]
PER_LABEL = TO_FILL[2:]  # the oa_type and oa_date cells are per query
EXTRA = ["rank", "query_id", "number", "kind", "earliest_pub_date", "basis", "alone", "on_pto892", "notes"]
YES_NO = ("yes", "no")
BASES = ("102", "103")
KINDS = ("US", "foreign", "NPL")
MEASURES = ("label_precision", "label_recall", "category_agreement")
PASS, FAIL, CHECK_MORE = "PASS", "FAIL", f"CHECK {config.VALIDATION_ROUND_SIZE} MORE"


def round_queries(queries: list[dict], round_: int) -> list[tuple[int, dict]]:
    """(rank, query) pairs of one round; rank is the 1-based position in the seeded list."""
    start = (round_ - 1) * config.VALIDATION_ROUND_SIZE
    return list(enumerate(queries[start:start + config.VALIDATION_ROUND_SIZE], start + 1))


def label_rows(queries: list[dict], members: dict[int, list[str]], round_: int) -> list[dict]:
    """The prefilled worksheet cells: one row per (query, claim-1 label)."""
    return [{"round": str(round_), "rank": str(rank), "query_id": q["query_id"],
             "app_number": q["app_number"], "publication_number": q["publication_number"],
             "priority_date": to_date(q["priority_date"]).isoformat(),
             "label_family_id": str(label["family_id"]), "label_category": label["category"],
             "family_members": " ".join(members[label["family_id"]])}
            for rank, q in round_queries(queries, round_)
            for label in sorted(q["labels"], key=lambda label: label["family_id"])]


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path.relative_to(config.ROOT)}")


def read_csv(path: Path, fields: list[str]) -> list[dict]:
    # utf-8-sig: a spreadsheet may save the file with a byte-order mark.
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise SystemExit(f"{path.name}: columns are {reader.fieldnames}, expected {fields}")
        rows = list(reader)
    if any(None in row for row in rows):
        raise SystemExit(f"{path.name}: a row has more cells than the header")
    return [{k: (v or "").strip() for k, v in row.items()} for row in rows]


def prepare() -> None:
    """Draw the list of 20 and write the round-1 worksheet. Never overwrites work in progress."""
    folder = config.VALIDATION_DIR
    targets = [config.VALIDATION_QUERIES, folder / config.VALIDATION_WORKSHEETS[1],
               folder / config.VALIDATION_EXTRA_REFS]
    if any(p.exists() for p in targets):
        raise SystemExit(f"{[p.name for p in targets if p.exists()]} exist in {folder}; delete them to draw again")
    queries, counts, members = validation_sample()
    write_json(config.VALIDATION_QUERIES, {
        "rule_counts": counts,
        "method": f"random.Random({config.SEED}).sample(sorted T2 query IDs, {config.VALIDATION_LIST_SIZE})",
        "queries": [{"rank": rank, "query_id": q["query_id"], "split": q["split"],
                     "app_number": q["app_number"], "publication_number": q["publication_number"],
                     "priority_date": to_date(q["priority_date"]).isoformat(), "claim1_labels": len(q["labels"])}
                    for rank, q in enumerate(queries, 1)],
        **provenance(),
    })
    write_csv(folder / config.VALIDATION_WORKSHEETS[1], PREFILLED + TO_FILL, label_rows(queries, members, 1))
    write_csv(folder / config.VALIDATION_EXTRA_REFS, EXTRA, [])
    print(json.dumps(counts, indent=2))


def number_key(number: str) -> str:
    """'US 2015/0123456 A1' and 'US-20150123456-A1' -> 'US20150123456A1'."""
    return re.sub(r"[^A-Z0-9]", "", number.upper())


def check_choice(row: dict, field: str, choices: tuple, where: str, problems: list[str]) -> None:
    if row[field] not in choices:
        problems.append(f"{where}: {field} is '{row[field]}', expected one of {', '.join(choices)}")


def check_date(row: dict, field: str, where: str, problems: list[str]) -> None:
    try:
        date.fromisoformat(row[field])
    except ValueError:
        problems.append(f"{where}: {field} is '{row[field]}', expected YYYY-MM-DD")


def check_use(row: dict, where: str, problems: list[str]) -> None:
    """Statute and alone/combined of a reference applied against claim 1."""
    check_choice(row, "basis", BASES, where, problems)
    check_choice(row, "alone", YES_NO, where, problems)
    if row["basis"] == "102" and row["alone"] == "no":
        problems.append(f"{where}: a 102 rejection rests on one reference, so alone must be yes")


def check_label_row(row: dict, problems: list[str]) -> None:
    where = f"{row['query_id']} family {row['label_family_id']}"
    if not row["oa_type"]:
        problems.append(f"{where}: oa_type is blank")
    check_date(row, "oa_date", where, problems)
    check_choice(row, "on_pto892", YES_NO, where, problems)
    check_choice(row, "applied_claim1", YES_NO, where, problems)
    if row["applied_claim1"] == "yes":
        check_use(row, where, problems)
        # The protocol's match rule: the cited number must be a member of the label's family.
        if number_key(row["recorded_number"]) not in {number_key(m) for m in row["family_members"].split()}:
            problems.append(f"{where}: recorded_number '{row['recorded_number']}' is not in family_members; "
                            f"copy it from there, or list the reference in {config.VALIDATION_EXTRA_REFS}")
    elif row["applied_claim1"] == "no" and any(row[f] for f in ("recorded_number", "basis", "alone")):
        problems.append(f"{where}: recorded_number, basis and alone stay blank when applied_claim1 is no")


def check_extra_row(row: dict, label_numbers: set[str], problems: list[str]) -> None:
    where = f"{config.VALIDATION_EXTRA_REFS} {row['query_id']} '{row['number']}'"
    if not row["number"]:
        problems.append(f"{where}: number is blank")
    check_choice(row, "kind", KINDS, where, problems)
    check_use(row, where, problems)
    check_choice(row, "on_pto892", YES_NO, where, problems)
    if row["kind"] == "US":
        check_date(row, "earliest_pub_date", where, problems)
    if number_key(row["number"]) in label_numbers:
        problems.append(f"{where}: belongs to a benchmark label family; record it on that worksheet row")


def check_rows(rows: list[dict], extras: list[dict]) -> None:
    """Stop with every problem at once, so one run lists everything left to fix."""
    problems = []
    for row in rows:
        check_label_row(row, problems)
    for query_id in {row["query_id"] for row in rows}:
        actions = {(r["oa_type"], r["oa_date"]) for r in rows if r["query_id"] == query_id}
        if len(actions) > 1:
            problems.append(f"{query_id}: oa_type and oa_date differ between its rows")
    checked = {(row["rank"], row["query_id"]) for row in rows}
    seen = set()
    for row in extras:
        if (row["rank"], row["query_id"]) not in checked:
            problems.append(f"{config.VALIDATION_EXTRA_REFS}: rank {row['rank']} {row['query_id']} "
                            "is not a query of a filled worksheet")
            continue
        label_numbers = {number_key(m) for r in rows if r["query_id"] == row["query_id"]
                         for m in r["family_members"].split()}
        check_extra_row(row, label_numbers, problems)
        key = (row["query_id"], number_key(row["number"]))
        if key in seen:
            problems.append(f"{config.VALIDATION_EXTRA_REFS}: {row['number']} is listed twice for {row['query_id']}")
        seen.add(key)
    if problems:
        raise SystemExit("\n".join([f"{len(problems)} problems in the worksheets:", *problems]))


def recorded_code(row: dict) -> str:
    """Applied alone (102, or 103 over one reference) is X; combined is Y."""
    return "X" if row["alone"] == "yes" else "Y"


def first_action_codes(category: str) -> set[str]:
    return {config.FIRST_ACTION_CODES[c] for c in category.split("|") if c in config.FIRST_ACTION_CODES}


def share(k: int, n: int) -> dict:
    return {"k": k, "n": n, "value": round(k / n, 4) if n else None}


def measures(c: Counter) -> dict:
    return {"label_precision": share(c["confirmed"], c["labels"]),
            "label_recall": share(c["confirmed"], c["confirmed"] + c["extra_us_before_priority"]),
            "category_agreement": share(c["agree"], c["confirmed"])}


def label_record(row: dict) -> dict:
    applied = row["applied_claim1"] == "yes"
    code = recorded_code(row) if applied else None
    return {"label_family_id": row["label_family_id"], "label_category": row["label_category"],
            **{f: row[f] for f in PER_LABEL}, "recorded_code": code,
            "agrees": code in first_action_codes(row["label_category"]) if applied else None}


def query_record(rank: int, rows: list[dict], extras: list[dict]) -> dict:
    priority = date.fromisoformat(rows[0]["priority_date"])
    # The T2 date rule: a US reference counts only if published before the query's priority date.
    extras = [{**e, "before_priority": e["kind"] == "US" and date.fromisoformat(e["earliest_pub_date"]) < priority}
              for e in extras]
    labels = [label_record(r) for r in rows]
    counts = Counter(
        labels=len(labels), confirmed=sum(label["recorded_code"] is not None for label in labels),
        agree=sum(label["agrees"] is True for label in labels),
        extra_us_before_priority=sum(e["before_priority"] for e in extras),
        extra_us_on_or_after_priority=sum(e["kind"] == "US" and not e["before_priority"] for e in extras),
        extra_foreign=sum(e["kind"] == "foreign" for e in extras),
        extra_npl=sum(e["kind"] == "NPL" for e in extras))
    return {"rank": rank, "query_id": rows[0]["query_id"], "app_number": rows[0]["app_number"],
            "priority_date": rows[0]["priority_date"], "oa_type": rows[0]["oa_type"],
            "oa_date": rows[0]["oa_date"], "counts": dict(counts), "measures": measures(counts),
            "labels": labels, "extra_refs": extras}


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z, p = config.WILSON_Z, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def pooled(records: list[dict]) -> dict:
    total = Counter()
    for r in records:
        total.update(r["counts"])
    out = measures(total)
    for s in out.values():
        s["ci95"] = wilson(s["k"], s["n"])
    return {"queries": len(records), "counts": dict(total), **out}


def exact(x: float) -> Fraction:
    # Thresholds as exact fractions, so 17/20 sits exactly on the 0.85 bound.
    return Fraction(str(x))


def at_least(s: dict, threshold: float) -> bool:
    return s["n"] > 0 and Fraction(s["k"], s["n"]) >= exact(threshold)


def near(s: dict, threshold: float) -> bool:
    border = exact(config.VALIDATION_BORDER)
    return s["n"] > 0 and exact(threshold) - border <= Fraction(s["k"], s["n"]) <= exact(threshold) + border


def borderline(p: dict) -> bool:
    return (near(p["label_precision"], config.VALIDATION_MIN_PRECISION)
            or near(p["label_recall"], config.VALIDATION_MIN_RECALL))


def passes(p: dict) -> bool:
    return (at_least(p["label_precision"], config.VALIDATION_MIN_PRECISION)
            and at_least(p["label_recall"], config.VALIDATION_MIN_RECALL))


def prefilled(row: dict) -> tuple:
    return tuple(row[f] for f in PREFILLED)


def read_round(queries: list[dict], members: dict, folder: Path, round_: int) -> list[dict] | None:
    """A round's worksheet rows after checking its prefilled cells; None if the file does not exist."""
    path = folder / config.VALIDATION_WORKSHEETS[round_]
    if not path.exists():
        return None
    rows = read_csv(path, PREFILLED + TO_FILL)
    if sorted(map(prefilled, rows)) != sorted(map(prefilled, label_rows(queries, members, round_))):
        raise SystemExit(f"{path.name}: prefilled columns differ from the benchmark; restore them")
    return rows


def score(rows: list[dict], extras: list[dict]) -> list[dict]:
    check_rows(rows, extras)
    ranks = sorted({int(r["rank"]) for r in rows})
    return [query_record(rank, [r for r in rows if int(r["rank"]) == rank],
                         [e for e in extras if int(e["rank"]) == rank]) for rank in ranks]


def validate_folder(queries: list[dict], members: dict, folder: Path) -> dict:
    """Apply the protocol's decision rule to the worksheets in folder."""
    first = read_round(queries, members, folder, 1)
    if first is None:
        raise SystemExit(f"no {config.VALIDATION_WORKSHEETS[1]} in {folder}; run: python -m claimtrace validate --sample")
    second = read_round(queries, members, folder, 2)
    use_second = second is not None and any(r[f] for r in second for f in TO_FILL)
    records = score(first + second if use_second else first, read_csv(folder / config.VALIDATION_EXTRA_REFS, EXTRA))
    round1 = pooled([r for r in records if r["rank"] <= config.VALIDATION_ROUND_SIZE])
    if not borderline(round1):
        if second is not None:
            raise SystemExit(f"round 1 is not borderline, but {config.VALIDATION_WORKSHEETS[2]} exists; "
                             "the protocol checks round 2 only after a borderline round 1")
        decision, final = (PASS if passes(round1) else FAIL), round1
    elif not use_second:
        if second is None:
            write_csv(folder / config.VALIDATION_WORKSHEETS[2], PREFILLED + TO_FILL, label_rows(queries, members, 2))
        decision, final = CHECK_MORE, round1
    else:
        final = pooled(records)
        decision = PASS if passes(final) else FAIL
    return {"decision": decision, "rounds_checked": 2 if use_second else 1,
            "category_flag": not at_least(final["category_agreement"], config.VALIDATION_MIN_AGREEMENT),
            "thresholds": {"min_precision": config.VALIDATION_MIN_PRECISION,
                           "min_recall": config.VALIDATION_MIN_RECALL, "border": config.VALIDATION_BORDER,
                           "min_agreement": config.VALIDATION_MIN_AGREEMENT},
            "pooled_round1": round1, "pooled_all": pooled(records) if use_second else None,
            "queries": records}


def print_report(result: dict) -> None:
    print(f"{'rank':>4}  {'query':<15}  {'precision':>9}  {'recall':>6}  {'agreement':>9}  "
          "foreign  npl  us_on_or_after_priority")
    for r in result["queries"]:
        precision, recall, agreement = (f"{r['measures'][m]['k']}/{r['measures'][m]['n']}" for m in MEASURES)
        c = r["counts"]
        print(f"{r['rank']:>4}  {r['query_id']:<15}  {precision:>9}  {recall:>6}  {agreement:>9}  {c['extra_foreign']:>7}  "
              f"{c['extra_npl']:>3}  {c['extra_us_on_or_after_priority']:>23}")
    for name in ("pooled_round1", "pooled_all"):
        if result[name]:
            print(f"{name}, {result[name]['queries']} queries:")
            for m in MEASURES:
                s = result[name][m]
                print(f"  {m}: {s['k']}/{s['n']} = {s['value']}, Wilson 95% {s['ci95']}")
    if result["category_flag"]:
        print(f"category agreement below {config.VALIDATION_MIN_AGREEMENT}: nDCG@10 and the grade slice get flagged")
    print(result["decision"])


def run_validate() -> None:
    queries, _, members = validation_sample()
    if not config.VALIDATION_QUERIES.exists():
        raise SystemExit(f"no {config.VALIDATION_QUERIES}; run: python -m claimtrace validate --sample")
    saved = [q["query_id"] for q in json.loads(config.VALIDATION_QUERIES.read_text())["queries"]]
    if saved != [q["query_id"] for q in queries]:
        raise SystemExit(f"{config.VALIDATION_QUERIES.name} differs from the seeded draw")
    result = validate_folder(queries, members, config.VALIDATION_DIR)
    inputs = {p.name: sha256_file(p) for p in sorted(config.VALIDATION_DIR.glob("*.csv"))}
    write_json(config.VALIDATION_RESULT, {**result, "inputs_sha256": inputs, **provenance()})
    print_report(result)
