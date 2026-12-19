# Project context

## Current state — Dense retrieval complete (Phases 1–6)

DevSearch is a working local semantic search engine for software engineering documentation. The ten-passage starter corpus is encoded locally, and the four dense backends are exposed through FastAPI. The initial dense retrieval implementation ends at Phase 6. Later enhancements are planned.

| Decision | Rationale |
| --- | --- |
| Python 3.12, project-local .venv | Isolated ML dependencies on macOS |
| sentence-transformers/all-MiniLM-L6-v2 | Lightweight 384-dimensional baseline for short passages |
| CPU inference | Consistent initial reference for later performance experiments |
| Ten-document JSON corpus (original software engineering passages) | Develop and validate the dense retrieval pipeline before larger ingestion |
| Encode title and content together | Give the model the content and its topic |
| NumPy float32 matrix (.npy) | Simple storage suitable for inspection and later vector operations |
| Document order matches matrix row order | Simple metadata association at prototype scale |

The model has a maximum input length of 256 wordpiece tokens. Longer technical pages will need passage splitting in a later ingestion step. See the [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

## Phase 1 acceptance criteria

- [x] Run the model locally and inspect the generated embeddings for the five starter passages.
- [x] Confirm one finite 384-dimensional float32 vector per document.
- [x] Confirm that vectors are saved and can be reloaded in the same document order.
- [x] Encode a search query using the same model and verify its shape is (384,).
- [x] Complete the local embedding experiments and document the relationship between documents, vectors, and storage in LEARNING_NOTES.md.

## Embedding experiments

The experiments below establish the embedding pipeline's verified baseline.

1. Completed — generated and inspected the five-document matrix and the example query vector.
2. Completed — expanded the corpus with five original software engineering passages and confirmed the predicted matrix shape (10, 384).
3. Completed — encoded the same Flutter query twice using the cached CPU model and confirmed exact and approximate equality.
4. Completed — measured the current matrix and calculated raw vector memory for 100,000 passages.
5. Completed — checked the ten L2 norms and verified unit length within 1e-6.
6. Completed — encoded the three example queries in a batch; every query has 384 dimensions.

All six experiments are recorded in LEARNING_NOTES.md.

## Phase 2 acceptance criteria

- [x] Implement dot product, Euclidean distance, L2 normalization, and cosine similarity with NumPy in `src/similarity.py`.
- [x] Verify known aligned, orthogonal, opposite, and scaled vectors, plus row-wise normalization.
- [x] Reject incompatible dimensions, nonfinite inputs, and zero-length vectors where normalization is required.
- [x] Run the four numerical unit tests successfully.

## Phase 3 acceptance criteria

- [x] Load and validate the ordered document matrix, including model/corpus/file fingerprints.
- [x] Normalize the corpus and use vectorized dot products to score every row by cosine similarity.
- [x] Rank descending, limit to top-K, and return the matching document metadata with optional category filtering.
- [x] Verify known rankings, empty matches, invalid inputs, and stale corpus detection in tests.
- [x] Perform a real local query. Flutter Performance ranked first (0.7263), Flutter State Management second (0.5274), and Flutter Lazy Lists third (0.5043). All 14 tests passed.

## Phase 4 acceptance criteria

- [x] Build IndexFlatIP and IndexHNSWFlat using normalized float32 vectors and inner product.
- [x] Verify FAISS exact top-K matches NumPy, including the real Flutter query.
- [x] Verify HNSW retrieval and category filtering; both FAISS tests passed.
- [x] Compare HNSW recall/latency against exact top-K on 5,000 seeded synthetic vectors and 30 queries, recording `benchmarks/ann_results.json`.

FAISS 1.16.1 was installed. On this machine, increasing efSearch from 8 to 128 increased ANN recall@10 from 0.157 to 0.840, while p50 search latency increased from 0.054 ms to 0.430 ms. This synthetic benchmark measures neighbor recovery, distinct from labeled document relevance.

## Phase 5 acceptance criteria

- [x] Create a 384-dimensional cosine Qdrant collection and upsert document vectors with associated payload metadata.
- [x] Use deterministic point UUIDs and a content-versioned collection name; reconnecting preserves point count.
- [x] Query top-K and filter by category. Local Qdrant returned the same three Flutter results as NumPy.
- [x] Pass both Qdrant tests, including persistence across client close/reopen and exact score parity.

Qdrant client 1.20.1 local persistent mode uses the project's .cache/qdrant directory. The same adapter supports a configured remote Qdrant URL; local mode is the verified baseline and requires no daemon or cloud service. A changed corpus creates a new collection without deleting older collections.

## Phase 6 acceptance criteria

- [x] Expose GET /health and POST /search with validated query, top-K, backend, and optional category.
- [x] Load model and indexes once during application lifespan and close Qdrant on shutdown.
- [x] Validate all four retrieval backends, request errors, and category filtering in two API tests.
- [x] Start a real localhost Uvicorn server, query all four backends and receive HTTP 200 with matching results, then shut it down.

FastAPI 0.168.3, Uvicorn 0.58.0, and HTTPX 0.29.0 were installed. The API is a local development service; authentication and production deployment are outside the initial development scope.

## Verification log

- 2026-12-19 — Initialized the project with Python 3.12.13, Sentence Transformers 6.3.0, NumPy 2.5.5, and PyTorch 2.16.0. Generated five real vectors on the CPU and saved data/embeddings.npy. Observed shape (5, 384), dtype float32, and a 7,808-byte .npy file (7,680 bytes of raw vectors plus a 128-byte header). Both artifact tests passed and pip check reported no broken requirements. Repeated the run with HF_HUB_OFFLINE=1 and the project-local model cache; both tests passed again. Query implementation and further experiments were pending.
- 2026-12-19 — Added the Flutter example query to src/embeddings.py, reusing the document model. Generated a finite float32 vector with shape (384,) offline. The query integration test and the two existing artifact tests passed. Further experiments were pending.
- 2026-12-19 — Corpus expansion experiment completed offline. Appended doc_006 through doc_010 (Flutter lazy lists, Dart isolates, Python context managers, Redis caching, and database transactions). The matrix grew from (5, 384) to (10, 384); the embedding dimension, dtype float32, and individual query shape (384,) stayed constant. Regenerated data/embeddings.npy and all three tests passed. Next experiment: encode the same sentence twice and compare the vectors with np.allclose.
- 2026-12-19 — Repeat-encoding experiment completed offline using two separate encode calls with the same model instance on CPU. Both vectors had shape (384,), np.array_equal and np.allclose (rtol=1e-5, atol=1e-8) returned True, and the maximum absolute difference was 0.0. Next experiment: measure the raw memory consumption of the saved matrix and estimate memory for 100,000 passages.
- 2026-12-19 — Raw memory experiment completed on the persisted (10, 384) float32 NumPy matrix. Measured 4 bytes per component, 1,536 bytes per vector, and 15,360 bytes of raw matrix data. The .npy file occupied 15,488 bytes (128 bytes of header). Extrapolated raw vector storage for 100,000 passages is 153,600,000 bytes (153.6 MB, approximately 146.48 MiB). This estimate covers vector data; model inference, document metadata, and future search indexes require additional memory. Next experiment: inspect L2 vector norms.
- 2026-12-19 — Finished Phase 1 offline. The ten document L2 norms ranged from 0.9999998807907104 to 1.0. Confirmed the cached MiniLM model includes a Normalize module after pooling. Encoded three queries with shape (3, 384), dtype float32, and finite values for every component. Regenerated and reloaded the corpus matrix and passed all five tests; pip check reported no broken requirements. Phase 1 acceptance criteria are complete. Phase 2 is pending.

- 2026-12-19 — Completed Phases 2–6 and verified the local semantic search API, exact and approximate retrieval, and Qdrant persistence.
