# DevSearch

A semantic search engine for software engineering documentation. DevSearch turns natural-language questions and documentation passages into dense vectors, retrieves the closest passages, and returns ranked results with their metadata.

The initial corpus covers Flutter, Dart, Python, databases, backend development, and security.

## Project status

The initial dense retrieval implementation (Phases 1–6) is complete. The current implementation has ten documentation passages, four dense retrieval backends, a local FastAPI service, and 20 passing tests.

| Phase | Implementation | Status |
| --- | --- | --- |
| 1 | Local document and query embeddings with Sentence Transformers | Complete |
| 2 | Vector mathematics using NumPy | Complete |
| 3 | Exact brute-force semantic search | Complete |
| 4 | FAISS exact and approximate nearest-neighbor retrieval | Complete |
| 5 | Persistent Qdrant vector storage and metadata filtering | Complete |
| 6 | FastAPI search endpoint | Complete |

Dense Passage Retrieval provides a research foundation for the dense retrieval implementation. Later milestones are tracked in [ROADMAP.md](ROADMAP.md). [DPR paper (Karpukhin et al., 2020)](https://arxiv.org/abs/2004.04906)

## Quick start

Tested on Apple Silicon macOS with Python 3.12.13. Dependency versions are recorded in `requirements.txt`.

Run these commands from the project root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.embeddings
python -m src.search "How can I make my Flutter app faster?" --top-k 3
```

The first embedding run downloads the public all-MiniLM-L6-v2 model. The model is cached in `.cache/models/` and inference runs on the local CPU. Local Qdrant mode requires no additional service or API key. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

Start the API.

```sh
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to submit a search request.

## Architecture

```mermaid
flowchart TD
    A[Documentation corpus] --> B[Title and passage preparation]
    B --> C[MiniLM document encoder]
    C --> D[Embedding matrix and manifest]
    D --> E[Dense retrieval backends]
    Q[Natural-language query] --> S[FastAPI or CLI]
    S --> F[MiniLM query encoder]
    F --> E
    E --> R[Top-K ranked documents and scores]
```

The corpus is encoded during preparation. At query time, DevSearch encodes the user's text using the same model and scores it against the stored document vectors. Every embedding row is associated with a unique document ID, title, content and category.

The model and retrieval indexes load once at API startup. The service reuses them for subsequent requests and closes Qdrant on shutdown.

## Local embeddings and vector mathematics

`src/embeddings.py` reads `data/documents.json` and encodes each document's title and content. The NumPy matrix is persisted in `data/embeddings.npy`, accompanied by a manifest containing the model identifier and corpus and embedding fingerprints. Stale or inconsistent artifacts are rejected at load time.

| Property | Verified result |
| --- | ---: |
| Embedding model | all-MiniLM-L6-v2 |
| Document count | 10 |
| Document matrix | (10, 384) |
| Example query matrix | (3, 384) |
| Data type | float32 |
| Bytes per document vector | 1,536 |
| Raw document vector memory | 15,360 bytes |
| Document L2 norms | Approximately 1.0 |
| Repeated encoding under identical conditions | Exact equality observed |

The original five-document experiment produced a `(5, 384)` matrix. As the document count increases, the matrix gains rows while the embedding dimensionality remains fixed. At 100,000 passages, storing the raw vectors at float32 precision would use 153.6 MB. The model accepts up to 256 wordpiece tokens per passage, and the starter corpus uses short passages.

`src/similarity.py` implements dot product, Euclidean distance, L2 normalization, and cosine similarity using NumPy. Cosine similarity compares vector direction. Once vectors are normalized, the dot product equals cosine similarity. Exact NumPy retrieval computes every document score and ranks the top-K by descending similarity.

After the public model has been cached, you can explicitly run DevSearch offline.

```sh
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1
python -m src.embeddings
```

Regenerate embeddings and restart the API after changing or reordering the corpus. The generated matrices, manifest, model cache, and virtual environment are excluded from Git.

## Retrieval backends

| Backend | Strategy | Implementation |
| --- | --- | --- |
| `numpy` | Brute-force cosine similarity | [src/search.py](src/search.py) |
| `faiss` | Exact inner product using IndexFlatIP | [src/faiss_search.py](src/faiss_search.py) |
| `hnsw` | Approximate nearest neighbors using IndexHNSWFlat | [src/faiss_search.py](src/faiss_search.py) |
| `qdrant` | Persisted cosine similarity search with payload filtering | [src/vector_store.py](src/vector_store.py) |

All four support top-K retrieval and category filtering. Cosine scores increase with similarity.

Each backend can run independently.

```sh
python -m src.search "How can I make my Flutter app faster?" --top-k 3
python -m src.faiss_search "How can I make my Flutter app faster?" --top-k 3
python -m src.faiss_search "How can I make my Flutter app faster?" --approximate --top-k 3
python -m src.vector_store "How can I make my Flutter app faster?" --category flutter --top-k 3
```

For the example query, the verified NumPy, FAISS flat, HNSW and Qdrant results agreed on the top three documents.

| Rank | Document | Cosine similarity |
| ---: | --- | ---: |
| 1 | Flutter Performance | 0.7263 |
| 2 | Flutter State Management | 0.5274 |
| 3 | Flutter Lazy Lists | 0.5043 |

### Qdrant storage

Qdrant's local persistent mode stores a content-versioned collection in `.cache/qdrant/`. Each point has a deterministic UUID, an embedding vector and a document payload. Reopening the collection preserves point identity and count. A changed corpus receives a new collection.

Set `QDRANT_URL` and, if needed, `QDRANT_API_KEY` to use a separately operated Qdrant server. The verified development configuration is local mode, which permits one process to open its storage directory at a time.

## FastAPI

With the server running in a separate terminal, check readiness and make a search request.

```sh
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"How can I make my Flutter app faster?","top_k":1,"backend":"qdrant","category":"flutter"}'
```

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Readiness, corpus size, dimensions and available backends |
| POST | `/search` | Natural-language top-K semantic retrieval |
| GET | `/docs` | Interactive OpenAPI documentation |

`POST /search` accepts the following JSON fields.

| Field | Type | Default / constraint |
| --- | --- | --- |
| `query` | string | Required, 1–1,000 characters after trimming |
| `top_k` | integer | 5, between 1 and 100 |
| `backend` | string | `numpy`, or `faiss`, `hnsw`, `qdrant` |
| `category` | string or null | null, exact category filter when supplied |

The example response below rounds the similarity for readability.

```json
{
  "query": "How can I make my Flutter app faster?",
  "backend": "qdrant",
  "score_kind": "cosine_similarity",
  "results": [
    {
      "id": "doc_001",
      "title": "Flutter Performance",
      "content": "Avoid unnecessary widget rebuilds to improve application rendering performance.",
      "category": "flutter",
      "source_url": null,
      "score": 0.7263
    }
  ]
}
```

Invalid requests receive HTTP 422. A valid category with no matches returns an empty list.

## ANN experiment

The seeded benchmark uses 5,000 synthetic 384-dimensional unit vectors and 30 queries, with exact FAISS search as its reference. It measures how HNSW's search breadth (`efSearch`) changes nearest-neighbor recovery and search latency.

| Index | Recall@10 against exact | Median latency | p95 latency |
| --- | ---: | ---: | ---: |
| FAISS flat | 100% | 0.391 ms | 0.438 ms |
| HNSW, efSearch=8 | 15.7% | 0.054 ms | 0.087 ms |
| HNSW, efSearch=32 | 43.7% | 0.149 ms | 0.201 ms |
| HNSW, efSearch=128 | 84.0% | 0.430 ms | 0.450 ms |

The flat index occupied approximately 7.68 MB serialized, while HNSW occupied 8.40 MB. Increasing search breadth improved recovery while increasing latency. These local measurements cover vector search only, excluding model inference. They use synthetic vectors; formal document relevance evaluation is part of the later roadmap.

Reproduce the experiment and inspect the [recorded results](benchmarks/ann_results.json).

```sh
python -m benchmarks.ann --output benchmarks/ann_results.json
```

## Testing

Run the tests after the document embeddings have been generated and the model cached.

```sh
python -m unittest discover -s tests -v
python -m pip check
```

The 20 passing tests cover embeddings, invalid vectors, similarity math, corpus integrity, exact rankings, FAISS, Qdrant persistence and filtering, and FastAPI validation. Real offline requests also returned HTTP 200 and matching top results from all four backends.

## Project structure

```text
devsearch/
├── data/
│   ├── documents.json
│   ├── embeddings.npy             # Generated
│   └── embeddings_manifest.json   # Generated
├── src/
│   ├── corpus.py                  # Metadata and artifact validation
│   ├── embeddings.py              # Local document/query encoding
│   ├── similarity.py              # NumPy vector mathematics
│   ├── search.py                  # Exact semantic search
│   ├── faiss_search.py            # FAISS flat and HNSW
│   ├── vector_store.py            # Qdrant integration
│   ├── service.py                 # Model and backend lifecycle
│   └── api.py                     # FastAPI
├── tests/
├── benchmarks/
│   ├── ann.py
│   └── ann_results.json
├── requirements.txt
├── AGENTS.md
├── LEARNING_NOTES.md
├── PROJECT_CONTEXT.md
└── ROADMAP.md
```

## Project documentation

- [LEARNING_NOTES.md](LEARNING_NOTES.md) — Technical concepts, experiments and engineering observations.
- [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) — engineering decisions, measured results and acceptance criteria.
- [ROADMAP.md](ROADMAP.md) — phased implementation and anchor papers.
