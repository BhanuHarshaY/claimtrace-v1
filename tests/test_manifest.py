import hashlib

import pytest

from claimtrace import config, index


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A fake repo root holding one local model folder with a tiny weights file."""
    monkeypatch.setattr(config, "ROOT", tmp_path)
    folder = tmp_path / "models" / "c" / "ft"
    folder.mkdir(parents=True)
    (folder / config.WEIGHTS_FILE).write_bytes(b"weights v1")
    return folder


def test_local_ref_is_relative_and_hashed(repo):
    ref = index.model_ref(str(repo))
    assert ref == {"source": "local", "path": "models/c/ft",
                   "weights_sha256": hashlib.sha256(b"weights v1").hexdigest()}


def test_local_model_outside_repo_raises(repo, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere")
    with pytest.raises(ValueError, match="outside the repo"):
        index.model_ref(str(outside))


def test_local_folder_without_single_weights_file_raises(repo):
    (repo / config.WEIGHTS_FILE).unlink()  # e.g. a sharded checkpoint
    with pytest.raises(FileNotFoundError, match=config.WEIGHTS_FILE):
        index.model_ref(str(repo))


def test_unpinned_hub_model_raises():
    with pytest.raises(ValueError, match="no pinned revision"):
        index.model_ref("someone/other-model")


def test_hub_ref_uses_pinned_revision(monkeypatch, tmp_path):
    weights = tmp_path / config.WEIGHTS_FILE
    weights.write_bytes(b"hub weights")
    calls = []
    monkeypatch.setattr(index, "hf_hub_download",
                        lambda repo_id, filename, revision: calls.append(revision) or str(weights))
    ref = index.model_ref(config.MODEL_ID)
    assert ref["revision"] == config.MODEL_REVISION and calls == [config.MODEL_REVISION]
    assert ref["weights_sha256"] == hashlib.sha256(b"hub weights").hexdigest()


def test_changed_weights_are_refused_before_loading(repo, monkeypatch):
    ref = index.model_ref(str(repo))
    (repo / config.WEIGHTS_FILE).write_bytes(b"weights v2")
    monkeypatch.setattr(index, "load_model", lambda *_: pytest.fail("model loaded despite mismatch"))
    with pytest.raises(SystemExit, match="rebuild the index"):
        index.load_verified(ref)
