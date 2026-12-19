"""Vector operations using NumPy, without a search library."""

import numpy as np


def _vector(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("Expected a nonempty, finite one-dimensional vector.")
    return vector


def _pair(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = _vector(left), _vector(right)
    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensionality.")
    return a, b


def dot_product(left: np.ndarray, right: np.ndarray) -> float:
    a, b = _pair(left, right)
    return float(np.sum(a * b))


def euclidean_distance(left: np.ndarray, right: np.ndarray) -> float:
    a, b = _pair(left, right)
    return float(np.sqrt(np.sum((a - b) ** 2)))


def l2_normalize(values: np.ndarray) -> np.ndarray:
    """Normalize a vector or each row of a matrix to unit length."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim not in (1, 2) or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected a nonempty, finite vector or matrix.")
    norms = np.sqrt(np.sum(array * array, axis=-1, keepdims=True))
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("L2 normalization requires finite, nonzero vector lengths.")
    return array / norms


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    a, b = _pair(left, right)
    return float(np.clip(dot_product(l2_normalize(a), l2_normalize(b)), -1.0, 1.0))
