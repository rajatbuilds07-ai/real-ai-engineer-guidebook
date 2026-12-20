# Day 14 — Freshness & Incremental Indexing (Doc Hashing & Stale Tombstones)

Re-embedding a 50,000-doc corpus every night burns GPU/API budget and slows freshness, while simply appending edited or new files leaves outdated 2024 chunks (`ghost chunks`) sticking inside Top-K retrieval.

## Key Engineering Takeaways

1. **SHA-256 Content Fingerprinting:** Normalize document and chunk text, store a `SHA-256` hash per doc/section, and skip re-embedding whenever the incoming hash matches (`~98.8%` compute saved at 1.2% daily churn).
2. **Delta-Only Embedding:** Re-embed and upsert only newly added or modified documents/sections rather than rebuilding the full index.
3. **Version Tombstones & Stale Pruning:** Whenever a document is edited or deleted, hard-delete or mark all chunk IDs of its superseded `doc_version` as `is_active=False` (and enforce `is_active=True` in query filters) so zero stale chunks are ever retrieved.

## Run the Demo

From the repository root (zero external installs required):

```bash
python day-14-incremental-rag-sync/incremental_sync_demo.py
```

## Next Episode

**Day 15 — Multi-Modal RAG: Charts, Slide Decks & Scanned Receipts:** Combine VLM visual summaries and image/text hybrid indexing so bar charts, flowcharts, and slide layouts become searchable and cited.
