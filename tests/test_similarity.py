import unittest

import numpy as np

from src.similarity import cosine_similarity, dot_product, euclidean_distance, l2_normalize


class SimilarityTests(unittest.TestCase):
    def test_dot_and_distance(self) -> None:
        self.assertEqual(dot_product([1, 2], [3, 4]), 11.0)
        self.assertEqual(euclidean_distance([0, 0], [3, 4]), 5.0)

    def test_normalization_for_vector_and_matrix(self) -> None:
        np.testing.assert_allclose(l2_normalize([3, 4]), [0.6, 0.8])
        normalized = l2_normalize([[3, 4], [0, 2]])
        np.testing.assert_allclose(normalized, [[0.6, 0.8], [0, 1]])

    def test_cosine_angles_and_magnitude_invariance(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1, 0], [2, 0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [-2, 0]), -1.0)

    def test_invalid_vectors(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [1])
        with self.assertRaises(ValueError):
            l2_normalize([0, 0])
        with self.assertRaises(ValueError):
            dot_product([np.nan], [1])
