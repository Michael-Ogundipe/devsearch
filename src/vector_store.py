"""Qdrant collection, persistent local storage, payloads, and vector queries."""

import argparse
import hashlib
import os
import threading
from dataclasses import asdict
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .corpus import Corpus, Document, load_corpus
from .embeddings import DATA_DIR, MODEL_NAME, load_model
from .search import SearchResult, encode_query
from .similarity import l2_normalize


def open_qdrant(path: Path | None = None) -> QdrantClient:
    url = os.environ.get("QDRANT_URL")
    if url:
        return QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY"))
    directory = path or DATA_DIR.parent / ".cache" / "qdrant"
    return QdrantClient(path=str(directory), force_disable_check_same_thread=True)


class QdrantSearch:
    def __init__(self, corpus: Corpus, client: QdrantClient) -> None:
        self.client = client
        self.dimensions = corpus.vectors.shape[1]
        self.lock = threading.RLock()
        # A changed corpus or model output receives a new immutable collection name.
        digest = hashlib.sha256(corpus.fingerprint.encode())
        digest.update(memoryview(np.ascontiguousarray(corpus.vectors)).cast("B"))
        self.collection = f"devsearch_{digest.hexdigest()[:24]}"

        if not client.collection_exists(self.collection):
            client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=self.dimensions, distance=models.Distance.COSINE),
            )

        vectors = l2_normalize(corpus.vectors)
        # Stable UUIDs make retries safe. A partial earlier upsert is repaired on startup.
        for start in range(0, len(corpus.documents), 256):
            points = [
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, f"devsearch:{document.id}")),
                    vector=vectors[i].tolist(),
                    payload=asdict(document),
                )
                for i, document in enumerate(corpus.documents[start:start + 256], start)
            ]
            client.upsert(collection_name=self.collection, points=points, wait=True)

        if client.count(self.collection, exact=True).count != len(corpus.documents):
            raise RuntimeError("Qdrant point count does not match the corpus.")

    def search_vector(
        self, query: np.ndarray, top_k: int = 5, category: str | None = None
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        vector = l2_normalize(query)
        if vector.shape != (self.dimensions,):
            raise ValueError("Query and document dimensions must match.")
        query_filter = None
        if category is not None:
            query_filter = models.Filter(
                must=[models.FieldCondition(key="category", match=models.MatchValue(value=category))]
            )
        with self.lock:
            points = self.client.query_points(
                collection_name=self.collection,
                query=vector.tolist(),
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            ).points
        return [SearchResult(Document(**point.payload), float(point.score)) for point in points]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the local or configured Qdrant collection.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--category")
    args = parser.parse_args()
    corpus = load_corpus(DATA_DIR, MODEL_NAME)
    client = open_qdrant()
    try:
        search = QdrantSearch(corpus, client)
        print("Collection:", search.collection)
        vector = encode_query(load_model(), args.query)
        for result in search.search_vector(vector, args.top_k, args.category):
            print(f"{result.score:.4f}  {result.document.id}  {result.document.title}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
