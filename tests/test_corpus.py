import sys

import pytest

from claimtrace import config
from claimtrace.__main__ import parse_args
from claimtrace.data import data_hash, load_patents


def test_paths_are_grouped_by_corpus():
    assert config.index_dir("vehicles_en", "ft") == config.INDEX_ROOT / "vehicles_en" / "ft"
    assert config.results_dir("vehicles_en") == config.RESULTS_ROOT / "vehicles_en"
    assert config.ft_model_dir("vehicles_en") == config.MODELS_ROOT / "vehicles_en" / "claimtrace-ft"


def test_unknown_corpus_raises():
    for helper in (config.results_dir, config.ft_model_dir, lambda c: config.index_dir(c, "base")):
        with pytest.raises(ValueError, match="unknown corpus 'nope'"):
            helper("nope")


@pytest.mark.parametrize("cmd", ["build", "bench", "eval", "errors", "t1"])
def test_cli_corpus_default_and_rejects_unknown(monkeypatch, cmd):
    monkeypatch.setattr(sys, "argv", ["claimtrace", cmd])
    assert parse_args().corpus == config.DEFAULT_CORPUS
    monkeypatch.setattr(sys, "argv", ["claimtrace", cmd, "--corpus", "nope"])
    with pytest.raises(SystemExit):
        parse_args()


def test_search_takes_corpus(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["claimtrace", "search", "tire", "--corpus", "vehicles_en"])
    assert parse_args().corpus == "vehicles_en"


def test_empty_data_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no patents_ipa"):
        load_patents(tmp_path)
    with pytest.raises(FileNotFoundError, match="no patents_ipa"):
        data_hash(tmp_path)
