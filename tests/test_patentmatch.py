import csv
import hashlib
import json
import zipfile

import pytest

from claimtrace import config, leakage, manifest, patentmatch as pm

CLAIM = "A tire comprising a tread"
DEPENDENT = "The tire according to Claim 1 wherein the tread has grooves"


def row(app, claim, paragraph, label, cited="EP9", day="20170308"):
    return {"application": app, "cited": cited, "claim": claim, "paragraph": paragraph, "label": label, "date": day}


ROWS = [row("EP1", CLAIM, "para x1", "1"), row("EP1", CLAIM, "para a1", "0"),
        row("EP1", DEPENDENT, "para x2", "1", day="20180131"), row("EP1", DEPENDENT, "para a1", "0"),
        row("EP2", CLAIM, "para x1", "1", cited="EP8"), row("EP2", CLAIM, "para a2", "0")]


def test_claims_are_grouped_by_application_and_text_with_one_x_and_one_a():
    claims, paragraphs, counts = pm.build(ROWS)
    assert len(claims) == 3 and len(paragraphs) == 4  # "para a1" is one paragraph for two claims
    first = next(c for c in claims if c["id"] == f"EP2:{pm.short_id(CLAIM)}")
    assert (first["x"], first["a"]) == (pm.short_id("para x1"), pm.short_id("para a2"))  # label 1 is X
    assert [c["dependent"] for c in claims] == [c["text"] == DEPENDENT for c in claims]
    assert counts == {"rows_read": 6, "rows_x": 3, "rows_a": 3, "claims": 3, "applications": 2,
                      "cited_documents": 2, "paragraphs": 4, "claims_x_equals_a": 0, "dependent_claims": 1,
                      "date_min": "2017-03-08", "date_max": "2018-01-31"}
    assert list(paragraphs) == sorted(paragraphs) and [c["id"] for c in claims] == sorted(c["id"] for c in claims)


@pytest.mark.parametrize("rows, message", [
    (ROWS + [row("EP2", CLAIM, "para x3", "1")], "exactly one X and one A.*EP2"),
    (ROWS + [row("EP3", CLAIM, "para x3", "2")], "label values"),
    (ROWS + [row("EP3", CLAIM, "", "1")], "empty claim or paragraph"),
])
def test_rows_the_protocol_does_not_cover_stop_the_build(rows, message):
    with pytest.raises(SystemExit, match=message):
        pm.build(rows)


@pytest.mark.parametrize("text, dependent", [("as in claims 2 to 4", True), ("of CLAIM 3", True),
                                             ("according to any of the preceding claims wherein", True),
                                             ("as claimed hereinafter", False)])
def test_dependent_claim_pattern(text, dependent):
    assert (pm.DEPENDENT.search(text) is not None) == dependent


def write_tsv(path, rows, drop=None):
    header = ["", "index", "claim_id", *config.PM_COLUMNS.values()]
    header = [h for h in header if h != drop]
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        for i, r in enumerate(rows):
            # claim_id ends with the opposite label: grouping must not depend on it.
            cells = {"": i, "index": i, "claim_id": f"{i}_{1 - int(r['label'])}",
                     **{column: r[key] for key, column in config.PM_COLUMNS.items()}}
            writer.writerow([cells[h] for h in header])


def test_rows_are_read_by_column_meaning(tmp_path):
    write_tsv(tmp_path / "t.tsv", [{**r, "claim": f"  {r['claim']} "} for r in ROWS])
    assert pm.read_rows(tmp_path / "t.tsv") == ROWS
    write_tsv(tmp_path / "u.tsv", ROWS, drop="text_b")
    with pytest.raises(SystemExit, match="text_b"):
        pm.read_rows(tmp_path / "u.tsv")


@pytest.fixture
def share(tmp_path, monkeypatch):
    """A fake HiDrive share serving a zip of ROWS, and a fake git reporting committed code."""
    source = tmp_path / "src"
    source.mkdir()
    write_tsv(source / config.PM_TSV, ROWS)
    with zipfile.ZipFile(source / config.PM_ZIP, "w") as archive:
        archive.write(source / config.PM_TSV, config.PM_TSV)
    data = (source / config.PM_ZIP).read_bytes()
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "PM_DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "PM_MANIFEST", tmp_path / "results" / "dataset_manifest.json")
    monkeypatch.setattr(config, "PM_ZIP_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(config, "T2B_LABEL_CHECK_CLAIMS", 2)
    monkeypatch.setattr(manifest, "git", lambda *args: "abc" if args[0] == "rev-parse" else "")
    monkeypatch.setattr(leakage, "training_texts", lambda corpus: (["unrelated training text"], {"corpus": corpus}))
    served = {"bytes": data, "downloads": 0}

    def fetch_share_file(path):
        served["downloads"] += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(served["bytes"])

    monkeypatch.setattr(pm, "fetch_share_file", fetch_share_file)
    return served


def test_zip_is_downloaded_once_and_only_kept_with_the_pinned_sha256(share):
    files = pm.download_zip()
    pm.download_zip()
    assert share["downloads"] == 1 and files["zip"]["sha256"] == config.PM_ZIP_SHA256
    assert (config.PM_DATA_DIR / config.PM_TSV).is_file()
    (config.PM_DATA_DIR / config.PM_ZIP).unlink()
    share["bytes"] = b"not the pinned zip"
    with pytest.raises(SystemExit, match="not the pinned"):
        pm.download_zip()
    assert not (config.PM_DATA_DIR / config.PM_ZIP).exists()


def test_fetch_writes_the_manifest_and_prints_the_label_check(share, capsys):
    pm.fetch()
    record = json.loads(config.PM_MANIFEST.read_text())
    assert record["counts"]["claims"] == 3 and record["leakage"]["text"]["overlaps"] == []
    assert record["labels"]["1"] == "X" and record["code_commit"]["dirty"] is False
    assert record["notes"]["claims_x_equals_a"] == []
    assert capsys.readouterr().out.count("--- label 1 (X)") == 2
    claims, paragraphs, loaded = pm.load()
    assert len(claims) == 3 and len(paragraphs) == 4 and loaded == record


def test_leakage_stops_the_build_and_the_run(share, monkeypatch):
    monkeypatch.setattr(leakage, "training_texts", lambda corpus: ([DEPENDENT], {"corpus": corpus}))
    with pytest.raises(SystemExit, match="leakage: 1 claims"):
        pm.fetch()
    with pytest.raises(SystemExit, match="leakage overlaps"):
        pm.load()


def test_run_refuses_a_manifest_of_uncommitted_code(share, monkeypatch):
    monkeypatch.setattr(manifest, "git", lambda *args: "abc" if args[0] == "rev-parse" else " M claimtrace/t2b.py")
    pm.fetch()
    with pytest.raises(SystemExit, match="uncommitted code"):
        pm.load()


def test_claims_with_the_same_x_and_a_text_are_counted_and_kept():
    rows = ROWS + [row("EP3", CLAIM, "para same", "1"), row("EP3", CLAIM, "para same", "0")]
    claims, _, counts = pm.build(rows)
    assert counts["claims_x_equals_a"] == 1 and len(claims) == 4
