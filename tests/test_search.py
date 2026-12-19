import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.corpus import Corpus, Document, load_corpus, read_documents, save_embeddings
from src.search import DenseSearch


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        docs = (
            Document("a", "Aligned", "Example", "one"),
            Document("b", "Orthogonal", "Example", "two"),
            Document("c", "Opposite", "Example", "one"),
        )
        vectors = np.array([[2, 0], [0, 1], [-1, 0]], dtype=np.float32)
        self.engine = DenseSearch(Corpus(docs, vectors, ""))

    def test_top_k_is_sorted_by_cosine(self) -> None:
        results = self.engine.search_vector([1, 0], 3)
        self.assertEqual([result.document.id for result in results], ["a", "b", "c"])
        np.testing.assert_allclose([result.score for result in results], [1, 0, -1])

    def test_filter_and_limit(self) -> None:
        results = self.engine.search_vector([1, 0], 9, "two")
        self.assertEqual([result.document.id for result in results], ["b"])
        self.assertEqual(self.engine.search_vector([1, 0], 5, "missing"), [])
        self.assertEqual(len(self.engine.search_vector([1, 0], 1)), 1)

    def test_invalid_query(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.search_vector([0, 0])
        with self.assertRaises(ValueError):
            self.engine.search_vector([1, 0, 0])
        with self.assertRaises(ValueError):
            self.engine.search_vector([1, 0], 0)


class CorpusTests(unittest.TestCase):
    def test_round_trip_and_stale_metadata_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            source = path / "documents.json"
            records = [{"id": "a", "title": "Title", "content": "Content", "category": "test"}]
            source.write_text(json.dumps(records))
            docs, fingerprint = read_documents(path)
            vectors = np.array([[1, 0]], dtype=np.float32)
            save_embeddings(path, vectors, fingerprint, "test")
            corpus = load_corpus(path, "test", dimensions=2)
            self.assertEqual(corpus.documents, docs)
            np.testing.assert_array_equal(corpus.vectors, vectors)
            records[0]["title"] = "Changed"
            source.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "changed"):
                load_corpus(path, "test", dimensions=2)

    def test_duplicate_ids_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            record = {"id": "a", "title": "Title", "content": "Content", "category": "test"}
            (path / "documents.json").write_text(json.dumps([record, record]))
            with self.assertRaisesRegex(ValueError, "unique"):
                read_documents(path)
