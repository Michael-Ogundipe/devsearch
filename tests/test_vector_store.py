import tempfile
import unittest
from contextlib import closing

import numpy as np
from qdrant_client import QdrantClient

from src.corpus import Corpus, Document
from src.search import DenseSearch
from src.vector_store import QdrantSearch


class QdrantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = Corpus(
            (
                Document("a", "First", "Content A", "one"),
                Document("b", "Second", "Content B", "two", "https://example.com/docs"),
                Document("c", "Third", "Content C", "one"),
            ),
            np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32),
            "test-corpus",
        )

    def test_qdrant_scores_match_exact_search_and_filter(self) -> None:
        with closing(QdrantClient(":memory:")) as client:
            engine = QdrantSearch(self.corpus, client)
            results = engine.search_vector([1, 0], 3)
            expected = DenseSearch(self.corpus).search_vector([1, 0], 3)
            self.assertEqual([r.document for r in results], [r.document for r in expected])
            np.testing.assert_allclose([r.score for r in results], [r.score for r in expected], atol=1e-6)
            self.assertEqual(engine.search_vector([1, 0], category="two")[0].document.id, "b")
            self.assertEqual(engine.search_vector([1, 0], category="missing"), [])

    def test_persistent_collection_reopens_without_duplicate_points(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with closing(QdrantClient(path=directory)) as client:
                first = QdrantSearch(self.corpus, client)
                collection = first.collection
            with closing(QdrantClient(path=directory)) as client:
                second = QdrantSearch(self.corpus, client)
                self.assertEqual(second.collection, collection)
                self.assertEqual(client.count(collection, exact=True).count, 3)
                self.assertEqual(second.search_vector([1, 0], 1)[0].document.id, "a")
