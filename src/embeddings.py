import argparse
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

if __package__:
    from .corpus import read_documents, save_embeddings
else:
    from corpus import read_documents, save_embeddings

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EXAMPLE_QUERY = "How can I make my Flutter app faster?"
EXAMPLE_QUERIES = [
    EXAMPLE_QUERY,
    "How can I speed up database queries?",
    "How can a web server handle many requests during I/O?",
]


def load_model(*, local_files_only: bool = False) -> SentenceTransformer:
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        cache_folder=str(DATA_DIR.parent / ".cache" / "models"),
        local_files_only=local_files_only,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local document embeddings.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    documents, fingerprint = read_documents(args.data_dir)
    texts = [document.text for document in documents]

    model = load_model()
    embeddings = model.encode(texts)

    print("Number of documents:", len(documents))
    print("Embedding shape:", embeddings.shape)
    print("Embedding data type:", embeddings.dtype)
    print("First embedding (first 10 dimensions):", embeddings[0][:10])
    print("Document L2 norms:", np.linalg.norm(embeddings, axis=1))
    print("Raw embedding memory (bytes):", embeddings.nbytes)

    save_embeddings(args.data_dir, embeddings, fingerprint, MODEL_NAME)

    query_embeddings = model.encode(EXAMPLE_QUERIES)
    print("Query embedding matrix shape:", query_embeddings.shape)
    for query, query_embedding in zip(EXAMPLE_QUERIES, query_embeddings):
        print("Query:", query)
        print("Query shape:", query_embedding.shape)
        print("Query data type:", query_embedding.dtype)
        print("Query embedding (first 10 dimensions):", query_embedding[:10])


if __name__ == "__main__":
    main()
