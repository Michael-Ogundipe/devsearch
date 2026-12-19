# Technical notes

## Embedding foundations

- Embedding fundamentals and the distinction between encoding and embedding.
- Transformer-based embedding generation.
- Embedding dimensionality and model selection.
- Contrastive learning fundamentals.
- Cosine similarity.

## Phase 1

An embedding model maps an input passage to a fixed-length numerical vector. For MiniLM the output has 384 components. In DevSearch, one matrix row represents one passage.

The initial pipeline combines each passage title with its content. Sentence Transformers handles tokenization, contextual transformer inference, and pooling to produce a vector per passage.

A matrix with five rows and 384 float32 columns contains 1,920 values and 7,680 bytes of raw vector data. The file format also stores metadata such as the shape and dtype.

Document vectors can be computed during ingestion and reused for subsequent queries. A query must be encoded using a compatible model and preprocessing policy so comparison is meaningful.

## Experiment observations

| Experiment | Observation | Interpretation |
| --- | --- | --- |
| Five-document matrix | Shape (5, 384), float32 | One row per document; 384 features per row |
| Ten-document matrix | Shape (10, 384), float32; all three tests passed | Corpus size determines row count; model determines vector dimensionality |
| Repeat encoding | Exact equality: True; allclose: True (rtol=1e-5, atol=1e-8); maximum absolute difference: 0.0 | Identical input produced reproducible vectors with the same model instance and CPU environment. Numerical tolerances help when comparing across different execution conditions. |
| Raw vector memory | 15,360 bytes for 10 vectors; 1,536 bytes per vector; 153.6 MB projected for 100,000 vectors | Raw storage scales with document count, embedding dimensionality, and data type |
| Vector norms | All ten L2 norms within 1e-6 of 1.0; observed range 0.9999998807907104 to 1.0 | The cached model includes a normalization module after pooling, so its output has unit length within numerical precision |
| Query vectors | Three queries, shape (3, 384) and dtype float32; each row is a finite 384-dimensional vector | Queries and documents share the model's embedding space for later similarity calculations |

### Repeat encoding

From the project root, encode the same string in two separate calls.

```python
import numpy as np
from src.embeddings import EXAMPLE_QUERY, load_model

model = load_model(local_files_only=True)
first = model.encode(EXAMPLE_QUERY)
second = model.encode(EXAMPLE_QUERY)

print(np.array_equal(first, second))
print(np.allclose(first, second, rtol=1e-5, atol=1e-8))
print(np.max(np.abs(first - second)))
```

Observed output: True, True, 0.0. The model computes the same vector in this repeat-encoding experiment. Hardware, numerical precision, and library versions can affect floating-point results, so model and environment versions matter for reproducibility.

### Raw vector memory

Load the persisted matrix and measure its data buffer.

```python
import numpy as np

embeddings = np.load("data/embeddings.npy")
bytes_per_vector = embeddings.shape[1] * embeddings.itemsize
print(embeddings.nbytes)
print(100_000 * bytes_per_vector)
```

The storage formula is N × d × bytes per numerical value. With 384-dimensional float32 vectors, each vector takes 1,536 bytes. The ten-document matrix contains 15,360 bytes, while the actual .npy file occupies 15,488 bytes because it includes a 128-byte header. At 100,000 documents, the raw vector matrix would occupy 153.6 MB (approximately 146.48 MiB). Application memory also includes model weights, temporary tensors, text metadata, and any future search index.

### L2 vector norms

The L2 norm is the square root of the sum of squared vector components. In a matrix, axis=1 computes a separate norm across the 384 columns of each document row.

```python
norms = np.linalg.norm(embeddings, axis=1)
print(norms)
```

The ten observed norms ranged from 0.9999998807907104 to 1.0. The cached model's modules.json lists Transformer, Pooling, and Normalize modules. Normalization scales a vector to unit length; small differences from 1 arise from finite-precision arithmetic.

### Query embeddings

The same model encoded the following three example search queries in a batch.

- How can I make my Flutter app faster?
- How can I speed up database queries?
- How can a web server handle many requests during I/O?

Passing a single string to model.encode produces a (384,) vector. Passing a list of three strings produces a (3, 384) matrix. The document matrix and the query matrix have different row counts and compatible column counts, enabling later vector similarity calculations.

Phase 1 completed with five passing tests covering document count, dimensions, dtype, finite values, unit norms, and individual and batched query embeddings.

## Phase 2: Vector mathematics

- Dot product: sum of corresponding component products; both direction and magnitude affect the result.
- Euclidean distance: square root of the sum of squared component differences. Smaller distances imply closer vectors.
- L2 normalization: divide each vector by its length. A zero vector has no defined direction.
- Cosine similarity: dot product divided by both lengths. Unit vectors reduce cosine similarity to a dot product, with scores from -1 to 1.

Study the implementations in `src/similarity.py` and tests in `tests/test_similarity.py`. Trace `[3, 4]` by hand; its L2 norm is 5 and its normalized values are `[0.6, 0.8]`. Explain why `[1, 0]` and `[2, 0]` have cosine similarity 1 even though their Euclidean distance is 1. Compare the score directions: larger cosine is better; smaller distance is better. All four numerical tests passed.

## Phase 3: Exact semantic search

`src/search.py` computes a query vector once, multiplies the normalized corpus matrix by that vector, and sorts scores in descending order. Every candidate is scored, so the result is exact for this embedding representation. Scoring costs O(Nd), and the stable full sort costs O(N log N) for N passages and d dimensions. Study why a query produces N scores and how the score index maps back to metadata. The manifest in `src/corpus.py` binds vectors to the source corpus and model; changing or reordering documents requires regeneration. Practice searching with a category filter and comparing a paraphrased query to an exact term. All 14 tests passed.

## Phase 4: FAISS and ANN

FAISS IndexFlatIP performs exact inner-product retrieval; with unit vectors, this ranks by cosine similarity. HNSW uses a navigable graph to search a subset of candidates. The graph degree (M), construction breadth (efConstruction), and search breadth (efSearch) influence build cost, storage, accuracy, and latency. Our synthetic benchmark recovered 15.7%, 43.7%, and 84.0% of exact top-10 neighbors with efSearch 8, 32, and 128 respectively. The graph used about 8.40 MB serialized, versus 7.68 MB for the exact flat index.

Read `src/faiss_search.py` and `benchmarks/ann.py`. Learn the difference between ANN recall against an exact oracle and human-labeled retrieval relevance. Try changing efSearch on a fixed dataset. Compare graph build time and query latency; higher recall can cost more. Category-specific indexes allow filtering in this prototype at the cost of duplicate vector storage. Both exact and approximate returned the same top-three documents as NumPy for the starter Flutter query. [FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

## Phase 5: Qdrant vector database

A collection is configured with vector dimensionality and a distance metric. Points contain an ID, vector, and payload used for metadata or filtering. Study why stable UUIDs make upserts retryable, why collection versions depend on both corpus and vector bytes, and how Qdrant applies category filters. Try the same query through NumPy and Qdrant and compare ranking and scores. Reopening the local collection preserved all points, with no duplicate IDs. Local client mode is convenient for development; a network service brings operational concerns such as indexing, concurrent access, and persistence backups. [Qdrant documentation](https://qdrant.tech/documentation/)

## Phase 6: FastAPI serving

Read `src/api.py` and `src/service.py`. The lifespan loads reusable models and indexes and releases storage on shutdown. Pydantic schemas validate requests and define JSON responses. Synchronous endpoint functions perform blocking model inference outside the event loop, with a model lock to serialize inference. Practice sending requests with different backends and top-K values from Swagger UI and compare scores. Understand why the API boundary should expose document IDs, score semantics and validation errors rather than library-specific tensor types. The live server returned HTTP 200 through NumPy, FAISS flat, HNSW, and Qdrant. [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/)

## Research reference

Read [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906). Study the dual encoders, relevance training objective, negative passages, and passage retrieval evaluation. Compare its trained query and document encoders with the single generic MiniLM encoder used in this project.
