"""Reproducible synthetic ANN scale check (no model inference included)."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.faiss_search import build_index
from src.similarity import l2_normalize

import faiss


def timed_search(index, queries: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    latencies = []
    results = []
    for vector in queries:
        start = perf_counter()
        _, rows = index.search(vector[None, :], k)
        latencies.append((perf_counter() - start) * 1000)
        results.append(rows[0])
    return np.stack(results), {
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
    }


def run(vector_count: int = 5000, query_count: int = 30, dimensions: int = 384) -> dict:
    if vector_count < 10 or query_count < 1 or dimensions < 1:
        raise ValueError("Use at least 10 vectors, one query, and one dimension.")
    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(42)
    vectors = l2_normalize(rng.standard_normal((vector_count, dimensions), dtype=np.float32))
    queries = l2_normalize(rng.standard_normal((query_count, dimensions), dtype=np.float32))
    k = 10

    start = perf_counter()
    exact = build_index(vectors)
    exact_build_ms = (perf_counter() - start) * 1000
    gold, exact_timing = timed_search(exact, queries, k)

    start = perf_counter()
    hnsw = build_index(vectors, approximate=True)
    hnsw_build_ms = (perf_counter() - start) * 1000
    comparisons = []
    for ef_search in (8, 32, 128):
        hnsw.hnsw.efSearch = ef_search
        positions, timing = timed_search(hnsw, queries, k)
        recall = np.mean([len(set(a) & set(b)) / k for a, b in zip(gold, positions)])
        comparisons.append({
            "ef_search": ef_search,
            "recall_at_10_vs_exact": float(recall),
            **timing,
        })

    return {
        "dataset": "seeded synthetic unit vectors; not a relevance benchmark",
        "vector_count": vector_count,
        "query_count": query_count,
        "dimensions": dimensions,
        "raw_vector_bytes": int(vectors.nbytes),
        "threads": 1,
        "exact": {"build_ms": exact_build_ms, "serialized_bytes": faiss.serialize_index(exact).nbytes, **exact_timing},
        "hnsw": {
            "m": 16,
            "ef_construction": 80,
            "build_ms": hnsw_build_ms,
            "serialized_bytes": faiss.serialize_index(hnsw).nbytes,
            "searches": comparisons,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=int, default=5000)
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.vectors, args.queries)
    serialized = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
