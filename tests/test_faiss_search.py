import unittest

import numpy as np

from src.corpus import Corpus, Document
from src.faiss_search import FaissSearch
from src.search import DenseSearch


class FaissTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        docs = tuple(Document(str(i), str(i), "test", "even" if i % 2 == 0 else "odd")
                     for i in range(20))
        vectors = np.random.default_rng(42).normal(size=(20, 8)).astype(np.float32)
        cls.corpus = Corpus(docs, vectors, "")
        cls.query = vectors[0]

    def test_exact_matches_brute_force(self) -> None:
        exact = DenseSearch(self.corpus).search_vector(self.query, 5)
        faiss_results = FaissSearch(self.corpus).search_vector(self.query, 5)
        self.assertEqual([r.document.id for r in exact], [r.document.id for r in faiss_results])
        np.testing.assert_allclose([r.score for r in exact], [r.score for r in faiss_results], atol=1e-6)

    def test_hnsw_returns_nearest_and_category_filter(self) -> None:
        engine = FaissSearch(self.corpus, approximate=True)
        self.assertEqual(engine.search_vector(self.query, 1)[0].document.id, "0")
        results = engine.search_vector(self.query, 100, "odd")
        self.assertTrue(all(result.document.category == "odd" for result in results))
        self.assertEqual(len(results), 10)
        self.assertEqual(engine.search_vector(self.query, category="missing"), [])
        self.assertGreater(engine.index_bytes(), 0)
