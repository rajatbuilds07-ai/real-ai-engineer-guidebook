# Day 17 — RAG Latency Optimization: Async Retrieval, Caching & Streaming

Running query rewrite, embedding, BM25, dense vector search, top-50 reranking, and blocking LLM completion one after another stacks ~4.5 seconds of blank spinner time. Parallelizing independent retrieval steps with `asyncio.gather`, caching query embeddings, capping reranking to top-15, and streaming tokens via SSE brings Time-to-First-Token (TTFT) under **700ms**.

## Key Engineering Takeaways

1. **Parallelize Independent Retrieval (`asyncio.gather`):** Run BM25 keyword search and dense vector search concurrently instead of sequentially.
2. **Cache Frequent Query Embeddings & Cap Reranking:** Reuse cached embeddings for hot queries and cap cross-encoder reranking at top-15 candidates.
3. **Stream Tokens Over SSE:** Return first tokens immediately (`TTFT < 700ms`) rather than waiting 2+ seconds for full completion.

## Run the Demo

```bash
python day-17-rag-latency-optimization/async_rag_pipeline.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 18 — Evaluating Retrieval Separately: Recall@K, MRR & NDCG**
