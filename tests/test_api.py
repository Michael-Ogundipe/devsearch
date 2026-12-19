import unittest

import numpy as np
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from src.api import create_app
from src.corpus import Corpus, Document
from src.service import SearchService


class FixedModel:
    def encode(self, query):
        return np.array([1, 0], dtype=np.float32)


def test_service() -> SearchService:
    corpus = Corpus(
        (
            Document("a", "Alpha", "Content A", "one"),
            Document("b", "Beta", "Content B", "two"),
        ),
        np.array([[1, 0], [0, 1]], dtype=np.float32),
        "api-fixture",
    )
    return SearchService(corpus, FixedModel(), QdrantClient(":memory:", force_disable_check_same_thread=True))


class ApiTests(unittest.TestCase):
    def test_health_and_backends(self) -> None:
        with TestClient(create_app(test_service)) as client:
            self.assertEqual(client.get("/health").json()["documents"], 2)
            for backend in ("numpy", "faiss", "hnsw", "qdrant"):
                response = client.post("/search", json={"query": "hello", "backend": backend, "top_k": 1})
                self.assertEqual(response.status_code, 200, backend)
                self.assertEqual(response.json()["results"][0]["id"], "a")
                self.assertEqual(response.json()["score_kind"], "cosine_similarity")

    def test_category_and_request_validation(self) -> None:
        with TestClient(create_app(test_service)) as client:
            response = client.post("/search", json={"query": "hello", "category": "two", "backend": "qdrant"})
            self.assertEqual(response.json()["results"][0]["id"], "b")
            for body in (
                {"query": " "},
                {"query": "foo", "top_k": 0},
                {"query": "foo", "backend": "invalid"},
                {"query": "foo", "mode": "hybrid"},
            ):
                self.assertEqual(client.post("/search", json=body).status_code, 422)
