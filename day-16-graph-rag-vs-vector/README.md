# Day 16 — GraphRAG vs Vector RAG: Solving Multi-Hop Relationship Queries

Flat Top-K vector search optimizes isolated chunk similarity (`cosine(query, chunk)`), so questions requiring relationship hops across 3+ separate documents (*"Which vendors share a parent company with our Tier-1 suppliers?"*) miss intermediate bridge chunks and fail silently. **GraphRAG** extracts `(Entity -> Relation -> Entity)` triples with `chunk_id` provenance so a bounded BFS traversal + vector hybrid retrieves the complete multi-hop evidence chain without blowing latency budgets.

## Key Engineering Takeaways

1. **Flat Vector Fails Multi-Hop Joins:** Surface keyword overlap ranks generic policy/FAQ chunks above intermediate corporate-filing or subsidiary bridge chunks (`C_02`, `C_03`), starving the LLM of the connective evidence.
2. **Store `chunk_id` Provenance on Every Edge:** Extract `(src, relation, dst, chunk_id)` triples at ingest time so traversing graph relationships resolves directly back to grounded source text instead of guessing from graph labels alone.
3. **Use Hybrid Graph + Vector Instead of Full-Corpus Graph Overkill:** Running global LLM graph summarization over every simple query can spike latency (~4s). Seed lightweight 2–3 hop entity traversal only when relationship paths exist and merge with vector hits (~700ms total pipeline budget).

## Run the Demo

```bash
python day-16-graph-rag-vs-vector/mini_graph_rag.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 17 — RAG Latency Optimization: Async Retrieval, Caching & Streaming**
