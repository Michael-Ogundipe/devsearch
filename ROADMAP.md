# Roadmap

| Phase | Milestone | Research reference | Status |
| --- | --- | --- | --- |
| 1 | Local document and query embeddings | DPR | Complete |
| 2 | Dot product, Euclidean distance, L2 normalization, cosine similarity using NumPy | DPR | Complete |
| 3 | Brute-force top-K semantic search | DPR | Complete |
| 4 | FAISS exact and approximate nearest-neighbor search | DPR | Complete |
| 5 | Qdrant vector database | DPR | Complete |
| 6 | FastAPI search endpoint | DPR | Complete |
| 7 | Keyword, dense, and hybrid retrieval plus reranking | ColBERT | Pending |
| 8 | Retrieval accuracy, memory, and latency evaluation | BEIR | Pending |

The initial dense retrieval implementation (Phases 1–6) is complete. See [LEARNING_NOTES.md](LEARNING_NOTES.md) for technical notes and [ANN results](benchmarks/ann_results.json) for the nearest-neighbor experiment. The remaining phases are planned.

## Research references

- Phases 1–6 — [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906), Karpukhin et al., 2020.
- Phase 7 — [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832), Khattab and Zaharia, 2020.
- Phase 8 — [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663), Thakur et al., 2021.
