"""Own the loaded model and search indexes for a process."""

import threading

from qdrant_client import QdrantClient

from .corpus import Corpus, load_corpus
from .embeddings import DATA_DIR, MODEL_NAME, load_model
from .faiss_search import FaissSearch
from .search import DenseSearch, SearchResult, encode_query
from .vector_store import QdrantSearch, open_qdrant


class SearchService:
    def __init__(self, corpus: Corpus, model, client: QdrantClient) -> None:
        self.corpus = corpus
        self.model = model
        self.client = client
        self.model_lock = threading.Lock()
        self.backends = {
            "numpy": DenseSearch(corpus),
            "faiss": FaissSearch(corpus),
            "hnsw": FaissSearch(corpus, approximate=True),
            "qdrant": QdrantSearch(corpus, client),
        }

    def search(
        self, query: str, top_k: int = 5, backend: str = "numpy", category: str | None = None
    ) -> list[SearchResult]:
        if backend not in self.backends:
            raise ValueError("Unknown dense retrieval backend.")
        with self.model_lock:
            vector = encode_query(self.model, query)
        return self.backends[backend].search_vector(vector, top_k, category)

    def close(self) -> None:
        self.client.close()


def open_service() -> SearchService:
    corpus = load_corpus(DATA_DIR, MODEL_NAME)
    model = load_model()
    client = open_qdrant()
    try:
        return SearchService(corpus, model, client)
    except BaseException:
        client.close()
        raise
