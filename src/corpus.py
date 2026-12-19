"""Read ordered corpus metadata and validate its persisted embeddings."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    content: str
    category: str
    source_url: str | None = None

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.content}"


@dataclass(frozen=True)
class Corpus:
    documents: tuple[Document, ...]
    vectors: np.ndarray
    fingerprint: str


def read_document_file(path: Path) -> tuple[tuple[Document, ...], str]:
    raw = path.read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list) or not records:
        raise ValueError("documents.json must contain a nonempty array.")

    documents = tuple(Document(**record) for record in records)
    fields = ("id", "title", "content", "category")
    if any(
        not isinstance(getattr(doc, field), str) or not getattr(doc, field).strip()
        for doc in documents
        for field in fields
    ):
        raise ValueError("Document IDs, titles, contents, and categories must be nonempty strings.")
    if len({doc.id for doc in documents}) != len(documents):
        raise ValueError("Document IDs must be unique.")
    if any(doc.source_url is not None and not isinstance(doc.source_url, str) for doc in documents):
        raise ValueError("Document source_url must be a string or null.")
    return documents, hashlib.sha256(raw).hexdigest()


def read_documents(data_dir: Path) -> tuple[tuple[Document, ...], str]:
    return read_document_file(data_dir / "documents.json")


def _file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_embeddings(data_dir: Path, vectors: np.ndarray, fingerprint: str, model: str) -> None:
    """Publish vectors and a manifest that detects stale or mismatched artifacts."""
    destination = data_dir / "embeddings.npy"
    manifest_path = data_dir / "embeddings_manifest.json"
    with tempfile.TemporaryDirectory(dir=data_dir, prefix=".embedding-") as directory:
        temporary_vectors = Path(directory) / destination.name
        temporary_manifest = Path(directory) / manifest_path.name
        np.save(temporary_vectors, vectors, allow_pickle=False)
        manifest = {
            "model": model,
            "corpus_sha256": fingerprint,
            "embeddings_sha256": _file_digest(temporary_vectors),
            "shape": list(vectors.shape),
            "dtype": str(vectors.dtype),
        }
        temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_vectors, destination)
        os.replace(temporary_manifest, manifest_path)


def load_corpus(data_dir: Path, model: str, dimensions: int = 384) -> Corpus:
    documents, fingerprint = read_documents(data_dir)
    vector_path = data_dir / "embeddings.npy"
    try:
        manifest = json.loads((data_dir / "embeddings_manifest.json").read_text())
    except FileNotFoundError as error:
        raise ValueError("Generate embeddings with python -m src.embeddings first.") from error

    if manifest["model"] != model or manifest["corpus_sha256"] != fingerprint:
        raise ValueError("The corpus or embeddings changed. Regenerate embeddings first.")

    with vector_path.open("rb") as file:
        if manifest["embeddings_sha256"] != hashlib.file_digest(file, "sha256").hexdigest():
            raise ValueError("The corpus or embeddings changed. Regenerate embeddings first.")
        file.seek(0)
        vectors = np.load(file, allow_pickle=False)
    if (
        vectors.shape != (len(documents), dimensions)
        or list(vectors.shape) != manifest["shape"]
        or str(vectors.dtype) != manifest["dtype"]
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Embeddings must have one finite float32 vector per document.")
    return Corpus(documents, vectors, fingerprint)
