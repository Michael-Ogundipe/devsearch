"""Exact brute-force semantic retrieval over the saved embedding matrix."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import Corpus, Document, load_corpus
from .similarity import l2_normalize


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float


def encode_query(model, query: str) -> np.ndarray:
    query = query.strip()
    if not query:
        raise ValueError("Search query cannot be empty.")
    return np.asarray(model.encode(query), dtype=np.float32)


class DenseSearch:
    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.normalized = l2_normalize(corpus.vectors)

    def search_vector(
        self, query: np.ndarray, top_k: int = 5, category: str | None = None
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        query = l2_normalize(query)
        if query.shape != (self.normalized.shape[1],):
            raise ValueError("Query and document dimensions must match.")

        indices = np.array(
            [i for i, doc in enumerate(self.corpus.documents) if category is None or doc.category == category],
            dtype=np.intp,
        )
        if not len(indices):
            return []
        scores = np.clip((self.normalized @ query)[indices], -1.0, 1.0)
        ranking = np.argsort(-scores, kind="stable")[:top_k]
        return [
            SearchResult(self.corpus.documents[indices[i]], float(scores[i]))
            for i in ranking
        ]


def main() -> None:
    from .embeddings import DATA_DIR, MODEL_NAME, load_model

    parser = argparse.ArgumentParser(description="Search documentation by cosine similarity.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--category")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    corpus = load_corpus(args.data_dir, MODEL_NAME)
    engine = DenseSearch(corpus)
    query = encode_query(load_model(), args.query)
    for result in engine.search_vector(query, args.top_k, args.category):
        print(f"{result.score:.4f}  {result.document.id}  {result.document.title}")
        print(f"        {result.document.content}")


if __name__ == "__main__":
    main()
