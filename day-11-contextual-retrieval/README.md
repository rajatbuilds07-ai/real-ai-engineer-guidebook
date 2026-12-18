# Day 11 — Contextual Retrieval & Late Chunking (Stop Orphan Chunks)

When you split long documents into 300–500 token chunks, sentences like `"Revenue 12% badha driven by annual renewals"` get detached from their **company name**, **fiscal quarter**, and **section heading**. Without that parent identity inside the chunk, both **Vector Search** and **BM25** silently miss the right chunk (or rank a distractor higher).

## Key Engineering Takeaways

1. **Contextual Retrieval (Prepend Identity Header):** At indexing time, generate a concise context prefix (`[DOC: ... | SECTION: ... | ENTITIES: ...]`) and prepend it to every chunk before generating embeddings and updating the BM25 index.
2. **Late Chunking (Full-Doc Attention First):** With long-context embedding models, run token-level transformer self-attention across the *entire* document first, then mean-pool/slice each chunk span so embeddings retain surrounding context without LLM prompt calls.
3. **Prefix Caching Saves ~88% Ingestion Cost:** Keep the full document prompt fixed as the shared cache prefix across all chunks from the same file (`~$1.00 -> ~$0.12/doc` normalized billing).

## Run the Demo

From the repository root (zero external installs required):

```bash
python day-11-contextual-retrieval/contextual_chunk_demo.py
```

## Next Episode

**Day 12 — Grounded Citations & Refusal Rules ('I Don't Know' Beats Guessing):** Enforce similarity thresholds and mandatory `[chunk_id]` citations so low-confidence retrieval refuses safely instead of hallucinating.
