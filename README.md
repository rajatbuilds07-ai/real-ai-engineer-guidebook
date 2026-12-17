# The Real AI Engineer Guidebook (100-Day Series)

Production-first code, architecture breakdowns, and real failure-to-fix patterns from the **100-Day AI Engineer Series** (`@rajatbuilds.ai`).

[Download the 2026 Production AI Engineer Roadmap (PDF)](./roadmap/The%20Real%20AI%20Engineer%20Roadmap%20(2026%20Production%20Edition).pdf)

---

## Episode Index

| Day | Layer | Topic | Folder |
| --- | --- | --- | --- |
| **Day 01** | Layer 1 | The Real 4-Layer AI Engineer Stack (Orientation) | [View Notes](./day-01-roadmap/) |
| **Day 02** | Layer 1 | Why Raw LLM Output Breaks in Production (Tokens, Context & Text) | [Notes & Demo Code](./day-02-tokens-context-raw-output/) |
| **Day 03** | Layer 1 | Controlling Context & Enforcing Structured Outputs (Pydantic + Retries) | [Notes & Demo Code](./day-03-context-and-structured-outputs/) |
| **Day 04** | Layer 2 | Why Naive Fixed-Size Chunking Breaks RAG Retrieval | [Notes & Demo Code](./day-04-rag-chunking/) |
| **Day 05** | Layer 2 | Hybrid Search (BM25 + Vectors + RRF) & Cross-Encoder Reranking | [Notes & Demo Code](./day-05-hybrid-search-reranking/) |
| **Day 06** | Layer 2 | Why Naive PyPDF Fails on Corporate PDFs (Layout-Aware Parsing & OCR) | [Notes & Demo Code](./day-06-layout-aware-pdf-ocr/) |
| **Day 07** | Layer 2 | Embeddings Under the Hood: Dimensions, Cosine vs Dot & Domain Mismatch | [Notes & Demo Code](./day-07-embeddings-similarity-math/) |
| **Day 08** | Layer 2 | Vector DB Indexing: Flat vs HNSW vs IVF (Recall vs Latency Trade-offs) | [Notes & Demo Code](./day-08-vector-indexing-hnsw/) |
| **Day 09** | Layer 2 | Multi-Tenant RAG Security: Pre-Filtering vs Post-Filtering Bugs | [Notes & Demo Code](./day-09-metadata-filtering-security/) |
| **Day 10** | Layer 2 | Query Transformation: HyDE, Multi-Query Expansion & Decomposition | [Notes & Demo Code](./day-10-query-transformation/) |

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
```
