"""Passages, BM25, embeddings, and the on-disk index with its manifest."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import bm25s
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

from claimtrace import config
from claimtrace.data import Patent, data_hash, load_patents


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(model_id: str, revision: str | None = None) -> SentenceTransformer:
    return SentenceTransformer(model_id, device=pick_device(), revision=revision)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights_path(ref: dict) -> Path:
    """The weights file of a manifest model reference: in the repo, or in the Hugging Face cache."""
    if ref["source"] == "local":
        path = config.ROOT / ref["path"] / config.WEIGHTS_FILE
        if not path.is_file():
            raise FileNotFoundError(f"no {config.WEIGHTS_FILE} in {config.ROOT / ref['path']}")
        return path
    # With a commit hash as revision this reads the cache and only downloads if the file is missing.
    return Path(hf_hub_download(ref["id"], config.WEIGHTS_FILE, revision=ref["revision"]))


def model_ref(model: str) -> dict:
    """Manifest reference: a local folder relative to the repo root, or the pinned Hub model."""
    if Path(model).is_dir():
        folder = Path(model).resolve()
        if not folder.is_relative_to(config.ROOT):
            raise ValueError(f"local model {folder} is outside the repo {config.ROOT}")
        ref = {"source": "local", "path": folder.relative_to(config.ROOT).as_posix()}
    elif model == config.MODEL_ID:
        ref = {"source": "hub", "id": model, "revision": config.MODEL_REVISION}
    else:
        raise ValueError(f"Hub model {model} has no pinned revision in config")
    return {**ref, "weights_sha256": sha256_file(weights_path(ref))}


def load_verified(ref: dict) -> SentenceTransformer:
    """Load the manifest's model; refuse if its weights differ from the ones that built the index."""
    actual = sha256_file(weights_path(ref))
    if actual != ref["weights_sha256"]:
        raise SystemExit(f"weights of {ref.get('path') or ref['id']} have sha256 {actual[:12]}, the "
                         f"index manifest expects {ref['weights_sha256'][:12]}; rebuild the index")
    if ref["source"] == "local":
        return load_model(str(config.ROOT / ref["path"]))
    return load_model(ref["id"], ref["revision"])


def build_settings(corpus: str, model: SentenceTransformer) -> dict:
    """Settings that shape the passages, BM25 tokens and embeddings of an index."""
    return {"data_dir": config.corpus_settings(corpus)["data_dir"].relative_to(config.ROOT).as_posix(),
            "lang": config.corpus_settings(corpus)["lang"], "batch_size": config.BATCH_SIZE,
            "max_seq_length": model.max_seq_length, "l2_normalized": True,
            "device": str(model.device)}


def encode(model, texts: list[str], progress: bool = False) -> np.ndarray:
    vectors = model.encode(texts, batch_size=config.BATCH_SIZE, show_progress_bar=progress)
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def tokenize(texts: list[str], lang: str) -> list[list[str]]:
    return bm25s.tokenize(texts, stopwords=lang, return_ids=False, show_progress=False)


def abstract_text(p: Patent) -> str:
    """The abstract passage: "title. abstract". Training uses the same text as its positive."""
    return ". ".join(part for part in (p.title, p.abstract) if part)


def build_passages(patents: list[Patent]) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Return (patent row, kind, ref, text) for every passage, in a fixed order."""
    rows, kinds, refs, texts = [], [], [], []

    def add(row: int, kind: str, ref: str, text: str) -> None:
        rows.append(row)
        kinds.append(kind)
        refs.append(ref)
        texts.append(text)

    for row, p in enumerate(patents):
        head = abstract_text(p)
        if head:
            add(row, "abstract", "abstract", head)
        for i, claim in enumerate(p.claims, start=1):
            ref = f"claim item {i} (headless)" if claim.headless else f"claim {claim.num}"
            add(row, "claim", ref, claim.text)
        for i, paragraph in enumerate(p.paragraphs, start=1):
            add(row, "description", f"para {i}", paragraph)
    return np.array(rows, dtype=np.int64), kinds, refs, texts


class Index:
    """Patents, passages, BM25, embeddings, and the encoder that made the embeddings."""

    def __init__(self, patents: list[Patent], emb: np.ndarray, bm25: bm25s.BM25, model: dict,
                 lang: str):
        self.patents = patents
        self.passage_patent, kinds, self.refs, self.texts = build_passages(patents)
        self.kinds = np.array(kinds)
        self.emb = emb
        self.bm25 = bm25
        self.model = model  # manifest model reference, see model_ref
        self.lang = lang  # BM25 queries must be tokenized like the indexed passages
        self.by_doc = {p.doc_number: row for row, p in enumerate(patents)}
        self._encoder = None

    @property
    def encoder(self) -> SentenceTransformer:
        # Loaded on first dense query so bm25-only searches never load the model.
        if self._encoder is None:
            self._encoder = load_verified(self.model)
        return self._encoder

    @classmethod
    def load(cls, corpus: str, name: str = config.INDEX_NAME) -> "Index":
        settings = config.corpus_settings(corpus)
        folder = config.index_dir(corpus, name)
        if not (folder / "manifest.json").exists():
            raise SystemExit(f"no index at {folder}; run build --corpus {corpus} first")
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest.get("corpus") != corpus or "model" not in manifest:
            raise SystemExit(f"manifest in {folder} is not a '{corpus}' manifest with a model "
                             "reference; run build again")
        if manifest["data_hash"] != data_hash(settings["data_dir"]):
            raise SystemExit(f"data changed since index '{corpus}/{name}' was built; run build again")
        patents = load_patents(settings["data_dir"], quiet=True)
        emb = np.load(folder / "embeddings.npy")
        index = cls(patents, emb, bm25s.BM25.load(folder / "bm25"), manifest["model"],
                    settings["lang"])
        if len(index.texts) != manifest["passages_total"]:
            raise SystemExit("passage count differs from manifest; run build again")
        return index


def index_identity(corpus: str, name: str) -> dict:
    """The manifest fields that identify an index, for results files: model, data hash, settings, size."""
    folder = config.index_dir(corpus, name)
    if not (folder / "manifest.json").exists():
        raise SystemExit(f"no index at {folder}; run build --corpus {corpus} first")
    manifest = json.loads((folder / "manifest.json").read_text())
    return {key: manifest[key] for key in ("model", "data_hash", "settings", "passages_total")}


def build_index(corpus: str, name: str = config.INDEX_NAME, model_name: str = config.MODEL_ID) -> None:
    """`model_name` is the pinned Hub id or a local model folder inside the repo."""
    start = time.perf_counter()
    settings = config.corpus_settings(corpus)
    patents = load_patents(settings["data_dir"])
    _, kinds, _, texts = build_passages(patents)
    counts = dict(Counter(kinds))
    print(f"passages {len(texts)}", counts)

    t = time.perf_counter()
    bm25 = bm25s.BM25()
    bm25.index(tokenize(texts, settings["lang"]), show_progress=False)
    print(f"bm25 index: {time.perf_counter() - t:.1f}s")

    ref = model_ref(model_name)
    model = load_verified(ref)
    print(f"embedding on {model.device}")
    t = time.perf_counter()
    emb = encode(model, texts, progress=True)
    embed_seconds = time.perf_counter() - t
    print(f"embeddings {emb.shape}: {embed_seconds:.1f}s")

    folder = config.index_dir(corpus, name)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "embeddings.npy", emb)
    bm25.save(folder / "bm25")
    manifest = {
        "corpus": corpus,
        "model": ref,
        "data_hash": data_hash(settings["data_dir"]),
        "settings": build_settings(corpus, model),
        "patents": len(patents),
        "passages_total": len(texts),
        "passages_by_kind": counts,
        "embed_seconds": round(embed_seconds, 1),
        "build_seconds": round(time.perf_counter() - start, 1),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {folder}  total {manifest['build_seconds']}s")
    flags = dict(sorted(Counter(f for p in patents for f in p.flags).items()))
    write_build_results(corpus, name, folder, manifest, str(model.device), flags)


def disk_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def write_build_results(corpus: str, name: str, folder: Path, manifest: dict, device: str,
                        flags: dict) -> None:
    """Copy build facts to results/, because index/ is never committed."""
    build = {
        "patents": manifest["patents"],
        "passages_total": manifest["passages_total"],
        "passages_by_kind": manifest["passages_by_kind"],
        "patents_flagged": flags,
        "embed_seconds": manifest["embed_seconds"],
        "device": device,
        "index_bytes": disk_bytes(folder),
        "embeddings_bytes": disk_bytes(folder / "embeddings.npy"),
        "bm25_bytes": disk_bytes(folder / "bm25"),
    }
    out_dir = config.results_dir(corpus)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A non-base index never overwrites build.json.
    path = out_dir / ("build.json" if name == config.INDEX_NAME else f"build_{name}.json")
    path.write_text(json.dumps(build, indent=2))
    print(json.dumps(build, indent=2))
    print(f"wrote {path}")
