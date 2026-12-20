# Day 13 — Semantic Routing for RAG: When NOT to Hit the Vector DB

Calling a Vector DB unconditionally on every user message (`"Hi"`, `"Summarize this message"`, `"How many orders today?"`) wastes **200–400ms** of latency and stuffs random PDF chunks into the LLM prompt—confusing the model when no retrieval was needed.

## Key Engineering Takeaways

1. **Pre-Call Semantic Anchor Matching (`~8ms`):** Compare the incoming query embedding against predefined intent anchor clusters (`chitchat`, `policy_docs`, `live_sql_metrics`, `pasted_context`) using fast cosine similarity instead of another LLM call.
2. **Route-Specific Execution:** Send casual greetings and pasted-text summaries straight to the fast LLM (`0` Vector DB calls) and send live numbers to SQL/analytics tools.
3. **Reserve RAG for Knowledge Queries:** Only trigger hybrid vector search + reranking when the user actually asks about domain/company docs—cutting noise to zero and slicing average latency nearly in half.

## Run the Demo

From the repository root (zero external installs required):

```bash
python day-13-semantic-rag-routing/semantic_router_demo.py
```

## Next Episode

**Day 14 — Freshness & Incremental Indexing (Doc Hashing & Stale Tombstones):** Use `SHA-256` content diffs and version tombstones so edited PDFs don't trigger expensive full re-indexes or leave ghost pricing clauses behind.
