# Day 07 — Production RAG: Embeddings Under the Hood (Cosine vs Dot, L2 Norm & Matryoshka)

Treating embedding models as plug-and-play black boxes silently breaks retrieval ranking. Unnormalized vector lengths bias dot-product scores, while generic English embeddings confuse medical, legal, and Hinglish domain terminology.

## Key Engineering Takeaways

1. **Match Metric & L2 Normalization**
   - Dot product depends on vector magnitude (`||q|| * ||v|| * cos(theta)`). Normalize vectors to unit length (`||v|| = 1.0`) and use **Cosine Similarity** consistently across indexing and query time.
2. **Matryoshka Dimension Shrinking**
   - Matryoshka embeddings pack primary semantic signal into leading dimensions—allowing safe truncation (e.g., `1536 -> 256` dims) to cut storage & memory cost by ~6x with minimal recall drop.
3. **Benchmark on Your Real Domain Queries**
   - Skip blind trust in public English leaderboards (MTEB). Evaluate models directly on your medical/legal/Hinglish queries and layer in **BM25 hybrid keywords** wherever domain terms slip.

## Run the Demo

```bash
python day-07-embeddings-similarity-math/embedding_similarity_demo.py
```

## Next Episode

- **Day 08:** Vector DB Indexing: Flat vs HNSW vs IVF (Recall vs Latency Trade-offs)
