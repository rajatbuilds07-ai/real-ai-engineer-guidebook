# Day 08 — Vector DB Indexing: Flat vs HNSW vs IVF (Recall vs Latency Trade-offs)

At 1,000 documents every vector database feels instant (~10 ms). At 5 million vectors, default brute-force Flat search computes distances against every vector (`O(N)` lag and query timeouts), while turning on approximate search without tuning drops your top relevant documents.

## Key Engineering Takeaways

1. **Ditch Brute-Force Flat at Million Scale (`O(N)` Trap)**
   - Exact Flat scans give 100% recall on tiny datasets, then stall production pipelines once collections reach millions of chunks.
2. **HNSW Multi-Layer Skip Highways**
   - Hierarchical Navigable Small World (HNSW) graphs route queries across coarse upper-layer highways into the target neighborhood in milliseconds (`<15 ms`).
3. **Tune `M` & `efSearch` + Measure Recall Before Shipping**
   - **`M`** controls graph edges per node (higher RAM + build time, better connectivity).
   - **`efSearch`** controls query-time beam width (recall vs latency knob).
   - Always run a pre-ship `Recall@K` gate before enabling quantized (`SQ8` / binary) or compressed indexes.

## Run the Demo

```bash
python day-08-vector-indexing-hnsw/hnsw_tradeoff_sim.py
```

## Next Episode

- **Day 09:** Multi-Tenant RAG Security: Pre-Filtering vs Post-Filtering Bugs
