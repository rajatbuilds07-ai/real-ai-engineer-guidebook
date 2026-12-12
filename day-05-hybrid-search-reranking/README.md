# Day 05 — Production RAG: Hybrid Search (BM25 + Vectors + RRF) & Reranking

Pure vector search captures semantic meaning, not exact keywords. When users search for exact error codes (`ERR-4092`), product SKUs (`AX-901`), or IDs, dense embeddings return similar-sounding paragraphs and bury the exact answer.

## Key Engineering Takeaways

1. **Hybrid Search (Dual Retrieval)**
   - **BM25 (Sparse Keyword):** Finds exact lexical matches for error codes, SKUs, and rare terms.
   - **Dense Vectors (Semantic):** Captures synonyms, paraphrased intent, and conceptual matches.
2. **Reciprocal Rank Fusion (RRF)**
   - Merges BM25 and Dense ranked lists cleanly using `score = sum(1 / (k + rank))` without arbitrary score-normalization hacks.
3. **Cross-Encoder Reranking (Top 20 → Top 3)**
   - Scores each `(query, candidate_chunk)` pair jointly for deep relevance and sends only the top 3 golden chunks to the LLM.

## Run the Demo

```bash
python day-05-hybrid-search-reranking/hybrid_rerank_demo.py
```

## Next Episode

- **Day 06:** Why Naive PyPDF Fails on Corporate PDFs (Layout-Aware Parsing & OCR)
