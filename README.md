# DevSearch

A semantic search engine for software engineering documentation. The starter corpus covers Flutter, Dart, Python, databases, backend development, and security.

The initial dense retrieval implementation (Phases 1–6) is complete. DevSearch has ten passages, four dense search backends, and a local FastAPI API. See [LEARNING_NOTES.md](LEARNING_NOTES.md) for technical notes.

## Setup

Use Python 3.12 and create an isolated environment from the project root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Generate document embeddings

```sh
python src/embeddings.py
python -m unittest discover -s tests -v
```

The first run requires internet access to retrieve the public [all-MiniLM-L6-v2 model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The downloaded model is cached in the project’s `.cache/models/` folder. Inference runs on the local machine. The starter script uses the CPU to establish a repeatable baseline.

The script reads `data/documents.json`, encodes each title and passage, and stores a NumPy matrix in `data/embeddings.npy`. Each row corresponds to the document at the same index in the JSON array. Regenerate the matrix after changing or reordering the corpus.

With the current ten-document corpus, the expected matrix shape is `(10, 384)`, with dtype `float32`. The original five-document experiment produced a `(5, 384)` matrix.

The script measures document vector memory and L2 norms, and encodes three example search queries using the same model. The query matrix has shape `(3, 384)`, with one in-memory vector per query. The regression suite covers vector math, embedding artifacts, indexes, filtering, and API request validation.

After the model has been cached, you can explicitly run it offline.

```sh
HF_HOME="$PWD/.cache/huggingface" HF_HUB_OFFLINE=1 python src/embeddings.py
```

See [ROADMAP.md](ROADMAP.md) for the planned phases and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for implementation decisions and progress.

## Exact semantic search

```sh
python -m src.search "How can I make my Flutter app faster?" --top-k 3
python -m src.search "frequent requests" --category backend
```

The NumPy implementation ranks every normalized document vector by cosine similarity. The generated manifest detects stale vectors when the corpus changes.

## FAISS exact and approximate retrieval

```sh
python -m src.faiss_search "How can I make my Flutter app faster?" --top-k 3
python -m src.faiss_search "How can I make my Flutter app faster?" --approximate
python -m benchmarks.ann --output benchmarks/ann_results.json
```

The ANN benchmark uses reproducible synthetic unit vectors to compare HNSW recall@10, latency, and serialized index sizes against FAISS flat search. The starter corpus is small, so its results alone would not demonstrate ANN's accuracy trade-off.

## Qdrant vector storage

```sh
python -m src.vector_store "How can I make my Flutter app faster?" --category flutter
```

Qdrant's local persistent mode stores a content-versioned collection in `.cache/qdrant`. To use a separately operated Qdrant server, configure `QDRANT_URL` and, if required, `QDRANT_API_KEY`. Local mode is the tested development default; only one process can open its storage directory at a time. Previous content-versioned collections are retained when the corpus changes.

## FastAPI

```sh
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/search -H 'Content-Type: application/json' -d '{"query":"How can I make my Flutter app faster?","top_k":3,"backend":"qdrant"}'
```

Open [Swagger UI](http://127.0.0.1:8000/docs) while the server runs. Available backends are `numpy`, `faiss`, `hnsw`, and `qdrant`. The optional `category` field filters returned documents.

The current milestone is a functional dense semantic search API. See [ROADMAP.md](ROADMAP.md) for planned enhancements.
