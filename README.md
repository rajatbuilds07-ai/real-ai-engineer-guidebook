# The Real AI Engineer Guidebook (100-Day Series)

A zero-hype, production-first curriculum building real AI engineering systems from **Foundations → Production RAG → Agents & MCP → Evals & Guardrails**.

> **Follow along:** [@rajatbuilds.ai](https://www.instagram.com/rajatbuilds.ai/) · **Interactive Hub & Articles:** [rajatbuilds.pages.dev](https://rajatbuilds.pages.dev/)

📘 **[Download the 2026 Production AI Engineer Roadmap (PDF)](./roadmap/The%20Real%20AI%20Engineer%20Roadmap%20(2026%20Production%20Edition).pdf)**

---

## Episode Index

| Day | Topic | Resources |
| :--- | :--- | :--- |
| **Day 01** | The Real 4-Layer AI Engineer Stack (Orientation) | [View Notes](./day-01-roadmap/) |
| **Day 02** | Why Raw LLM Output Breaks in Production (Tokens, Context & Text) | [Notes & Demo Code](./day-02-tokens-context-raw-output/) |
| **Day 03** | Controlling Context & Enforcing Structured Outputs (Pydantic + Retries) | [Notes & Demo Code](./day-03-context-and-structured-outputs/) |
| **Day 04** | Why Naive Fixed-Size Chunking Breaks RAG Retrieval | [Notes & Demo Code](./day-04-rag-chunking/) |
| **Day 05** | Hybrid Search (BM25 + Vectors + RRF) & Cross-Encoder Reranking | [Notes & Demo Code](./day-05-hybrid-search-reranking/) |
| **Day 06** | Why Naive PyPDF Fails on Corporate PDFs (Layout-Aware Parsing & OCR) | [Notes & Demo Code](./day-06-layout-aware-pdf-ocr/) |
| **Day 07** | Embeddings Under the Hood: Dimensions, Cosine vs Dot & Domain Mismatch | [Notes & Demo Code](./day-07-embeddings-similarity-math/) |
| **Day 08** | Vector DB Indexing: Flat vs HNSW vs IVF (Recall vs Latency Trade-offs) | [Notes & Demo Code](./day-08-vector-indexing-hnsw/) |
| **Day 09** | Multi-Tenant RAG Security: Pre-Filtering vs Post-Filtering Bugs | [Notes & Demo Code](./day-09-metadata-filtering-security/) |
| **Day 10** | Query Transformation: HyDE, Multi-Query Expansion & Decomposition | [Notes & Demo Code](./day-10-query-transformation/) |
| **Day 11** | Contextual Retrieval & Late Chunking (Stop Orphan Chunks) | [Notes & Demo Code](./day-11-contextual-retrieval/) |
| **Day 12** | Grounded Citations & Refusal Rules ('I Don't Know' Beats Guessing) | [Notes & Demo Code](./day-12-citations-and-refusal/) |
| **Day 13** | Semantic Routing for RAG: When NOT to Hit the Vector DB | [Notes & Demo Code](./day-13-semantic-rag-routing/) |
| **Day 14** | Freshness & Incremental Indexing (Doc Hashing & Stale Tombstones) | [Notes & Demo Code](./day-14-incremental-rag-sync/) |
| **Day 15** | Multi-Modal RAG: Charts, Slide Decks & Scanned Receipts | [Notes & Demo Code](./day-15-multimodal-rag/) |
| **Day 16** | GraphRAG vs Vector RAG: Solving Multi-Hop Relationship Queries | [Notes & Demo Code](./day-16-graph-rag-vs-vector/) |
| **Day 17** | RAG Latency Optimization: Async Retrieval, Caching & Streaming | [Notes & Demo Code](./day-17-rag-latency-optimization/) |
| **Day 18** | Evaluating Retrieval Separately: Recall@K, MRR & NDCG | [Notes & Demo Code](./day-18-retrieval-eval-metrics/) |
| **Day 19** | Evaluating Faithfulness & Context Precision (Automated RAG Evals) | [Notes & Demo Code](./day-19-rag-faithfulness-evals/) |
| **Day 20** | End-to-End Production RAG Blueprint (Layer 2 Master Architecture) | [Notes & Demo Code](./day-20-production-rag-blueprint/) |
| **Day 21** | How LLMs Generate Text: Prefill vs Decode & Memory Bandwidth | [Notes & Demo Code](./day-21-prefill-vs-decode/) |
| **Day 22** | Attention & KV-Cache Explained: Why Long Context Explodes VRAM & Cost | [Notes & Demo Code](./day-22-kv-cache-explained/) |
| **Day 23** | Prompt & Prefix Caching: Cutting Repeated Context Bills by 50–90% | [Notes & Demo Code](./day-23-prefix-caching/) |
| **Day 24** | Temperature, Top-P, Seed & The Determinism Myth in Production | [Notes & Demo Code](./day-24-temperature-determinism-myth/) |
| **Day 25** | Streaming SSE & Perceived Latency (TTFT vs Total Generation Time) | [Notes & Demo Code](./day-25-sse-streaming-ttft/) |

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
python day-17-rag-latency-optimization/async_rag_pipeline.py
python day-18-retrieval-eval-metrics/retrieval_metrics_eval.py
python day-19-rag-faithfulness-evals/faithfulness_checker.py
python day-20-production-rag-blueprint/rag_pipeline_skeleton.py
python day-21-prefill-vs-decode/latency_profiler_sim.py
python day-22-kv-cache-explained/kv_cache_memory_calc.py
python day-23-prefix-caching/prefix_cache_ordering.py
python day-24-temperature-determinism-myth/sampling_stability_test.py
python day-25-sse-streaming-ttft/sse_stream_demo.py
```
