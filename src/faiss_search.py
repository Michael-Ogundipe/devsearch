"""FAISS exact and HNSW cosine retrieval using normalized float32 vectors."""

import argparse

import numpy as np

from .corpus import Corpus, load_corpus
from .embeddings import DATA_DIR, MODEL_NAME, load_model
from .search import SearchResult, encode_query
from .similarity import l2_normalize

import faiss  # Import Torch through embeddings before FAISS on macOS ARM.


def build_index(vectors: np.ndarray, approximate: bool = False, ef_search: int = 32):
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.size or ef_search < 1:
        raise ValueError("Expected a nonempty matrix and a positive ef_search.")
    if approximate:
        index = faiss.IndexHNSWFlat(matrix.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
        index.hnsw.efSearch = ef_search
    else:
        index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index


class FaissSearch:
    def __init__(self, corpus: Corpus, approximate: bool = False, ef_search: int = 32) -> None:
        self.corpus = corpus
        self.approximate = approximate
        self.ef_search = ef_search
        normalized = l2_normalize(corpus.vectors)
        self.indices = {None: np.arange(len(corpus.documents), dtype=np.intp)}
        for category in sorted({doc.category for doc in corpus.documents}):
            self.indices[category] = np.array(
                [i for i, doc in enumerate(corpus.documents) if doc.category == category],
                dtype=np.intp,
            )
        self.indexes = {
            category: build_index(normalized[rows], approximate, ef_search)
            for category, rows in self.indices.items()
        }

    def search_vector(
        self, query: np.ndarray, top_k: int = 5, category: str | None = None
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        vector = l2_normalize(query)
        if vector.shape != (self.corpus.vectors.shape[1],):
            raise ValueError("Query and document dimensions must match.")
        if category not in self.indexes:
            return []
        rows = self.indices[category]
        scores, positions = self.indexes[category].search(
            np.ascontiguousarray(vector[None, :]), min(top_k, len(rows))
        )
        return [
            SearchResult(self.corpus.documents[rows[position]], float(np.clip(score, -1.0, 1.0)))
            for score, position in zip(scores[0], positions[0])
            if position >= 0
        ]

    def index_bytes(self) -> int:
        """Size of FAISS's serialized indexes, including category-specific copies."""
        return sum(faiss.serialize_index(index).nbytes for index in self.indexes.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare FAISS exact and approximate search.")
    parser.add_argument("query")
    parser.add_argument("--approximate", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--category")
    args = parser.parse_args()
    corpus = load_corpus(DATA_DIR, MODEL_NAME)
    engine = FaissSearch(corpus, args.approximate)
    vector = encode_query(load_model(), args.query)
    for result in engine.search_vector(vector, args.top_k, args.category):
        print(f"{result.score:.4f}  {result.document.id}  {result.document.title}")


if __name__ == "__main__":
    main()
