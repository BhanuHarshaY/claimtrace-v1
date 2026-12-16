import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from claimtrace import config, manifest, pab
from claimtrace import validation as v
from claimtrace.index import sha256_file

OA = {"oa_type": "Non-Final Rejection", "oa_date": "2021-06-01", "on_pto892": "yes"}
X = {"applied_claim1": "yes", "basis": "102", "alone": "yes"}
Y = {"applied_claim1": "yes", "basis": "103", "alone": "no"}
NO = {"applied_claim1": "no"}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Rounds of 2 queries, so each hand-made worksheet stays small."""
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "VALIDATION_ROUND_SIZE", 2)
    return tmp_path


def query(n: int, categories: list[str]) -> dict:
    """Query n has label families n*100, n*100 + 1, ... with the given benchmark categories."""
    return {"query_id": f"us_oa:{n}", "app_number": f"1600000{n}", "publication_number": f"US2020000000{n}A1",
            "priority_date": 20200101,
            "labels": [{"family_id": n * 100 + i, "category": c} for i, c in enumerate(categories)]}


def members(queries: list[dict]) -> dict[int, list[str]]:
    return {label["family_id"]: [f"US{label['family_id']}B2"] for q in queries for label in q["labels"]}


def worksheet(folder, queries: list[dict], fills: list[dict], round_: int = 1) -> None:
    """The prefilled worksheet of a round, filled by hand: fills[i] goes into row i."""
    rows = v.label_rows(queries, members(queries), round_)
    for row, fill in zip(rows, fills, strict=True):
        # The number as a PTO-892 prints it, so the match must normalize it.
        number = f"US-{row['label_family_id']}-B2" if fill.get("applied_claim1") == "yes" else ""
        row.update({**OA, "recorded_number": number, **fill})
    v.write_csv(folder / config.VALIDATION_WORKSHEETS[round_], v.PREFILLED + v.TO_FILL, rows)


def extras(folder, rows: list[dict]) -> None:
    base = {"basis": "103", "alone": "no", "on_pto892": "yes", "earliest_pub_date": ""}
    v.write_csv(folder / config.VALIDATION_EXTRA_REFS, v.EXTRA, [{**base, **r} for r in rows])


def run(folder, queries: list[dict]) -> dict:
    return v.validate_folder(queries, members(queries), folder)


def two_queries() -> list[dict]:
    return [query(1, ["oa_X", "oa_Y"]), query(2, ["oa_X|oa_Y", "oa_Y|oa_later_X"]),
            query(3, ["oa_X"]), query(4, ["oa_Y"])]


def test_pass_and_extra_refs_outside_the_date_rule_are_counted_separately(folder):
    queries = two_queries()
    worksheet(folder, queries, [X, Y, X, Y])
    extras(folder, [{"rank": "1", "query_id": "us_oa:1", "number": "JP2015123456A", "kind": "foreign"},
                    {"rank": "2", "query_id": "us_oa:2", "number": "Smith 2010", "kind": "NPL"},
                    {"rank": "2", "query_id": "us_oa:2", "number": "US9999999B2", "kind": "US",
                     "earliest_pub_date": "2020-01-01"}])  # on the priority date: fails the date rule
    result = run(folder, queries)
    p = result["pooled_round1"]
    assert result["decision"] == v.PASS and not result["category_flag"]
    assert [p[m]["value"] for m in v.MEASURES] == [1.0, 1.0, 1.0]
    assert (p["counts"]["extra_foreign"], p["counts"]["extra_npl"], p["counts"]["extra_us_on_or_after_priority"]) == (1, 1, 1)


def test_fail_and_a_missed_us_ref_lowers_recall(folder):
    queries = two_queries()
    worksheet(folder, queries, [X, NO, NO, NO])
    extras(folder, [{"rank": "1", "query_id": "us_oa:1", "number": "US 2015/0123456 A1", "kind": "US",
                     "earliest_pub_date": "2015-05-07"}])
    result = run(folder, queries)
    p = result["pooled_round1"]
    assert result["decision"] == v.FAIL
    assert (p["label_precision"]["value"], p["label_recall"]["value"]) == (0.25, 0.5)
    assert not (folder / config.VALIDATION_WORKSHEETS[2]).exists()


def twenty_labels() -> list[dict]:
    return [query(n, ["oa_X"] * 10) for n in (1, 2, 3, 4)]


@pytest.mark.parametrize("confirmed, decision", [(16, v.FAIL), (17, v.CHECK_MORE), (19, v.CHECK_MORE), (20, v.PASS)])
def test_borderline_bounds_are_included(folder, confirmed, decision):
    worksheet(folder, twenty_labels(), [X] * confirmed + [NO] * (20 - confirmed))
    extras(folder, [])
    assert run(folder, twenty_labels())["decision"] == decision
    assert (folder / config.VALIDATION_WORKSHEETS[2]).exists() == (decision == v.CHECK_MORE)


def test_borderline_round_1_is_decided_on_both_rounds(folder):
    worksheet(folder, twenty_labels(), [X] * 17 + [NO] * 3)  # precision 0.85
    extras(folder, [])
    assert run(folder, twenty_labels())["decision"] == v.CHECK_MORE
    assert run(folder, twenty_labels())["decision"] == v.CHECK_MORE  # round 2 still blank
    worksheet(folder, twenty_labels(), [X] * 20, round_=2)
    result = run(folder, twenty_labels())
    assert result["decision"] == v.PASS and result["rounds_checked"] == 2
    assert result["pooled_all"]["label_precision"]["value"] == 0.925  # 37 / 40


def test_round_2_without_a_borderline_round_1_is_refused(folder):
    worksheet(folder, twenty_labels(), [X] * 17 + [NO] * 3)
    extras(folder, [])
    run(folder, twenty_labels())  # writes the round-2 worksheet
    worksheet(folder, twenty_labels(), [X] * 20)  # round 1 corrected to a clear pass
    with pytest.raises(SystemExit, match="not borderline"):
        run(folder, twenty_labels())


def test_xy_flag_uses_first_action_codes_only(folder):
    queries = two_queries()
    # Family 100 is oa_X but recorded combined (Y); family 201 is X only in a later action (D-037).
    worksheet(folder, queries, [Y, Y, X, X])
    extras(folder, [])
    result = run(folder, queries)
    assert result["decision"] == v.PASS and result["category_flag"]
    assert result["pooled_round1"]["category_agreement"]["value"] == 0.5


@pytest.mark.parametrize("fills, extra, message", [
    ([{**X, "recorded_number": "US1234567B2"}, Y, X, Y], [], "not in family_members"),
    ([{**X, "alone": "no"}, Y, X, Y], [], "102 rejection"),
    ([{**X, "oa_type": ""}, Y, X, Y], [], "oa_type is blank"),
    ([X, Y, X, {**Y, "oa_date": "2021-07-01"}], [], "oa_type and oa_date differ"),
    ([NO, Y, X, Y], [{"rank": "1", "query_id": "us_oa:1", "number": "US100B2", "kind": "US",
                      "earliest_pub_date": "2019-01-01"}], "belongs to a benchmark label family"),
    ([X, Y, X, Y], [{"rank": "3", "query_id": "us_oa:3", "number": "US1B2", "kind": "US",
                     "earliest_pub_date": "2019-01-01"}], "not a query of a filled worksheet"),
])
def test_invalid_worksheets_are_refused(folder, fills, extra, message):
    worksheet(folder, two_queries(), fills)
    extras(folder, extra)
    with pytest.raises(SystemExit, match=message):
        run(folder, two_queries())


def test_edited_prefilled_cells_are_refused(folder):
    queries = two_queries()
    worksheet(folder, queries, [X, Y, X, Y])
    extras(folder, [])
    queries[0]["labels"][0]["category"] = "oa_Y"  # the benchmark now disagrees with the file
    with pytest.raises(SystemExit, match="prefilled columns differ"):
        run(folder, queries)


def test_wilson_interval():
    assert v.wilson(5, 10) == [0.2366, 0.7634]
    assert v.wilson(0, 0) is None


def oa_query(query_id, source="us_oa", cpc=("B60K6/20",), claims=((1, "A vehicle comprising a motor."),)):
    return {"query_id": query_id, "source": source, "family_id": 1, "priority_date": 20200101,
            "cpc_current": list(cpc), "cpc_printed": None, "claims": [{"num": n, "text": t} for n, t in claims]}


def label(query_id, family, rel="1", keep=True, earliest=20190101):
    return {"query_id": query_id, "family_id": family, "category": "oa_X", "rel_claims": rel, "keep": keep,
            "date_ok": True, "family_earliest_publication_date": earliest}


def test_t2_query_rules_apply_in_order():
    queries = [oa_query("ptab:1", source="ptab"), oa_query("a", cpc=("G06F1/00",)),
               oa_query("b", claims=((11, "A car."),)), oa_query("c"), oa_query("d"), oa_query("e")]
    qrels = [label("c", 7, rel="2,3"), label("d", 8, keep=False),
             label("e", 9, rel="3|1,2"),  # claim 1 in the second part
             label("e", 10, earliest=20200101),  # published on the priority date
             label("e", 1)]  # the query's own family
    kept, counts = pab.t2_queries(queries, qrels)
    assert [q["query_id"] for q in kept] == ["e"] and [x["family_id"] for x in kept[0]["labels"]] == [9]
    assert counts == {"queries_read": 6, "rule1_office_action": 5, "rule2_b60": 4, "rule3_claim1": 3,
                      "rule4_claim1_label": 1, "claim1_labels": 1, "flagged_labels_failing_recheck": 2,
                      "claim1_labels_with_claim1_outside_first_part": 1}


def test_cancelled_claim_1_stops():
    with pytest.raises(SystemExit, match="cancelled"):
        pab.t2_queries([oa_query("f", claims=((1, "1 . (canceled)"),))], [label("f", 9)])


def test_rel_claims_reads_the_pipe_as_a_list_separator():
    assert pab.rel_claims("1,15|9") == [[1, 15], [9]]
    assert pab.rel_claims(None) == []


def test_sample_is_seeded_and_ignores_input_order():
    ids = [f"us_oa:{i}" for i in range(50)]
    sample = pab.sample_validation(ids)
    assert len(set(sample)) == config.VALIDATION_LIST_SIZE and set(sample) <= set(ids)
    assert pab.sample_validation(ids[::-1]) == sample


EARLIER = "2026-12-09"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """One validation file served by a fake Hub; the fake git reports state.commit and state.dirty."""
    source = tmp_path / "hub.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3]}), source)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "PAB_DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "PAB_MANIFEST", tmp_path / "results" / "dataset_manifest.json")
    monkeypatch.setattr(config, "PAB_VALIDATION_FILES", {"table": "table/table.parquet"})
    info = SimpleNamespace(path="table/table.parquet", size=source.stat().st_size,
                           lfs=SimpleNamespace(sha256=sha256_file(source)))
    monkeypatch.setattr(pab, "HfApi", lambda: SimpleNamespace(get_paths_info=lambda *a, **k: [info]))
    state = SimpleNamespace(downloads=0, commit="old", dirty=True, path=tmp_path / "data" / info.path)

    def download(repo, repo_file, local_dir, **kwargs):
        path = Path(local_dir) / repo_file
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, path)
            state.downloads += 1
        return str(path)

    monkeypatch.setattr(pab, "hf_hub_download", download)
    monkeypatch.setattr(manifest, "git", lambda *args: state.commit if args[0] == "rev-parse"
                        else "M claimtrace/pab.py" if state.dirty else "")
    return state


def fetch(hub, commit: str, dirty: bool) -> dict:
    hub.commit, hub.dirty = commit, dirty
    pab.fetch_validation_files()
    return json.loads(config.PAB_MANIFEST.read_text())


def first_fetch(hub, dirty: bool = True) -> dict:
    """The first manifest, dated as if it was written on an earlier day."""
    record = fetch(hub, "old", dirty)
    record["sources"][0]["downloaded"] = EARLIER
    manifest.write_json(config.PAB_MANIFEST, record)
    return record


def test_fetch_replaces_a_dirty_record_and_keeps_the_date_when_nothing_is_downloaded(hub, capsys):
    old = first_fetch(hub)
    new = fetch(hub, "new", dirty=False)
    assert hub.downloads == 1 and new["files"] == old["files"]
    assert new["sources"][0]["downloaded"] == EARLIER
    assert new["code_commit"] == {"commit": "new", "dirty": False, "paths_checked": list(config.CODE_PATHS)}
    assert "commit old (dirty: true) -> new (dirty: false)" in capsys.readouterr().out


def test_fetch_uses_today_when_a_file_is_downloaded(hub):
    old = first_fetch(hub)
    hub.path.unlink()
    new = fetch(hub, "new", dirty=False)
    assert hub.downloads == 2 and new["files"] == old["files"]
    assert new["sources"][0]["downloaded"] == datetime.now(timezone.utc).date().isoformat()


@pytest.mark.parametrize("was_dirty, now_dirty", [(False, False), (False, True), (True, True)])
def test_fetch_only_checks_files_unless_a_dirty_record_meets_committed_code(hub, was_dirty, now_dirty):
    first_fetch(hub, dirty=was_dirty)
    before = config.PAB_MANIFEST.read_bytes()
    fetch(hub, "new", dirty=now_dirty)
    assert config.PAB_MANIFEST.read_bytes() == before
