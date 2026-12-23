# The Real AI Engineer Guidebook (100 Days)

Runnable production code, architecture patterns, and engineering notes accompanying **@rajatbuilds.ai** — 100 Days of Production AI Engineering.

📄 [Download the 2026 Production AI Engineer Roadmap (PDF)](./roadmap/The%20Real%20AI%20Engineer%20Roadmap%20(2026%20Production%20Edition).pdf)

---

## Episode Index

| Day | Module | Topic | Code & Notes |
| --- | --- | --- | --- |
| Day 01 | Layer 1 — Foundations | The Real 4-Layer AI Engineer Stack (Orientation) | [View Notes](./day-01-roadmap/) |
| Day 02 | Layer 1 — Foundations | Why Raw LLM Output Breaks in Production (Tokens, Context & Text) | [Notes & Demo Code](./day-02-tokens-context-raw-output/) |
| Day 03 | Layer 1 — Foundations | Controlling Context & Enforcing Structured Outputs (Pydantic + Retries) | [Notes & Demo Code](./day-03-context-and-structured-outputs/) |
| Day 04 | Layer 2 — Production RAG | Why Naive Fixed-Size Chunking Breaks RAG Retrieval | [Notes & Demo Code](./day-04-rag-chunking/) |
| Day 05 | Layer 2 — Production RAG | Hybrid Search (BM25 + Vectors + RRF) & Cross-Encoder Reranking | [Notes & Demo Code](./day-05-hybrid-search-reranking/) |
| Day 06 | Layer 2 — Production RAG | Why Naive PyPDF Fails on Corporate PDFs (Layout-Aware Parsing & OCR) | [Notes & Demo Code](./day-06-layout-aware-pdf-ocr/) |
| Day 07 | Layer 2 — Production RAG | Embeddings Under the Hood: Dimensions, Cosine vs Dot & Domain Mismatch | [Notes & Demo Code](./day-07-embeddings-similarity-math/) |
| Day 08 | Layer 2 — Production RAG | Vector DB Indexing: Flat vs HNSW vs IVF (Recall vs Latency Trade-offs) | [Notes & Demo Code](./day-08-vector-indexing-hnsw/) |
| Day 09 | Layer 2 — Production RAG | Multi-Tenant RAG Security: Pre-Filtering vs Post-Filtering Bugs | [Notes & Demo Code](./day-09-metadata-filtering-security/) |
| Day 10 | Layer 2 — Production RAG | Query Transformation: HyDE, Multi-Query Expansion & Decomposition | [Notes & Demo Code](./day-10-query-transformation/) |
| Day 11 | Layer 2 — Production RAG | Contextual Retrieval & Late Chunking (Stop Orphan Chunks) | [Notes & Demo Code](./day-11-contextual-retrieval/) |
| Day 12 | Layer 2 — Production RAG | Grounded Citations & Refusal Rules ('I Don't Know' Beats Guessing) | [Notes & Demo Code](./day-12-citations-and-refusal/) |
| Day 13 | Layer 2 — Production RAG | Semantic Routing for RAG: When NOT to Hit the Vector DB | [Notes & Demo Code](./day-13-semantic-rag-routing/) |
| Day 14 | Layer 2 — Production RAG | Freshness & Incremental Indexing (Doc Hashing & Stale Tombstones) | [Notes & Demo Code](./day-14-incremental-rag-sync/) |
| Day 15 | Layer 2 — Production RAG | Multi-Modal RAG: Charts, Slide Decks & Scanned Receipts | [Notes & Demo Code](./day-15-multimodal-rag/) |
| Day 16 | Layer 2 — Production RAG | GraphRAG vs Vector RAG: Solving Multi-Hop Relationship Queries | [Notes & Demo Code](./day-16-graph-rag-vs-vector/) |

---

## Quickstart

### 1. Setup (run once)

```bash
git clone https://github.com/rajatbuilds07-ai/real-ai-engineer-guidebook.git
cd real-ai-engineer-guidebook
pip install -r requirements.txt
```

### 2. Run any episode's demo

```bash
python day-02-tokens-context-raw-output/demo_production_breaks.py
python day-03-context-and-structured-outputs/structured_output_demo.py
python day-04-rag-chunking/day4_chunking.py
python day-05-hybrid-search-reranking/hybrid_rerank_demo.py
python day-06-layout-aware-pdf-ocr/pdf_parsing_comparison.py
python day-07-embeddings-similarity-math/embedding_similarity_demo.py
python day-08-vector-indexing-hnsw/hnsw_tradeoff_sim.py
python day-09-metadata-filtering-security/tenant_filter_demo.py
python day-10-query-transformation/query_transform_demo.py
python day-11-contextual-retrieval/contextual_chunk_demo.py
python day-12-citations-and-refusal/grounded_citation_gate.py
python day-13-semantic-rag-routing/semantic_router_demo.py
python day-14-incremental-rag-sync/incremental_sync_demo.py
python day-15-multimodal-rag/multimodal_index_pattern.py
python day-16-graph-rag-vs-vector/mini_graph_rag.py
```
