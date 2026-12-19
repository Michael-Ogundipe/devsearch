import json
import unittest
from pathlib import Path

import numpy as np

from src.embeddings import EXAMPLE_QUERIES, EXAMPLE_QUERY, load_model

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class EmbeddingArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (DATA_DIR / "documents.json").open(encoding="utf-8") as file:
            cls.documents = json.load(file)
        cls.embeddings = np.load(DATA_DIR / "embeddings.npy")

    def test_one_vector_per_document(self) -> None:
        self.assertEqual(self.embeddings.shape, (len(self.documents), 384))

    def test_vectors_are_finite_float32(self) -> None:
        self.assertEqual(self.embeddings.dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(self.embeddings).all())

    def test_document_vectors_have_unit_norm(self) -> None:
        norms = np.linalg.norm(self.embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=0, atol=1e-6)


class QueryEmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_model(local_files_only=True)

    def test_query_has_one_finite_float32_vector(self) -> None:
        embedding = self.model.encode(EXAMPLE_QUERY)

        self.assertEqual(embedding.shape, (384,))
        self.assertEqual(embedding.dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(embedding).all())

    def test_query_batch_has_one_finite_vector_per_query(self) -> None:
        embeddings = self.model.encode(EXAMPLE_QUERIES)

        self.assertEqual(embeddings.shape, (len(EXAMPLE_QUERIES), 384))
        self.assertEqual(embeddings.dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(embeddings).all())


if __name__ == "__main__":
    unittest.main()
