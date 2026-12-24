# Day 20 — End-to-End Production RAG Blueprint (Layer 2 Master Architecture)

A 10-line `load -> split -> embed -> ask` tutorial wrapper breaks on day one against real enterprise documents, multi-tenant permissions, and silent hallucinations. Production RAG is a two-half engineering pipeline with automated quality gates.

## Key Engineering Takeaways

1. **Offline Ingestion Half:** Combine layout-aware PDF/OCR parsing, hash-delta incremental sync, and contextual parent-child chunks.
2. **Online Retrieval & Generation Half:** Enforce tenant metadata pre-filtering -> Hybrid BM25 + Vector + RRF -> Cross-Encoder rerank -> strict schema, inline `[chunk_id]` citations, and confidence refusal gates.
3. **CI Evaluation Half:** Continuously measure isolated retrieval (`Recall@K`, `MRR`) and generation faithfulness before deploying changes.

## Run the Demo

```bash
python day-20-production-rag-blueprint/rag_pipeline_skeleton.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 21 — How LLMs Generate Text: Prefill vs Decode & Memory Bandwidth**
