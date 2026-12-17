# Day 10 — Query Transformation: HyDE, Multi-Query Expansion & Decomposition

Users write short, casual, or multi-part questions (`"enterprise refund rule"` or `"Compare SLA credits, PII retention & SSO setup?"`) while production docs are written in formal technical or legal language (`"SLA service credit clause"`). Embedding a raw user query directly causes silent retrieval misses.

## Key Engineering Takeaways
- **Expand with Multi-Query (`3x`):** Use an LLM rewriter to generate multiple technical phrasings of a vague query, run them in parallel against your vector DB, and merge rankings with **Reciprocal Rank Fusion (RRF)**.
- **Decompose Multi-Part Prompts:** A single averaged embedding dilutes multi-topic questions across unrelated vector subspaces. Split compound queries into focused sub-questions before searching.
- **Use HyDE for Vague Queries:** Prompt the LLM to generate a short **hypothetical document** answering the query, embed that synthetic draft instead of the raw prompt, and match **doc-to-doc similarity**.

## Run the Demo
```bash
python day-10-query-transformation/query_transform_demo.py
```

## Next Episode
**Day 11 — Contextual Retrieval & Late Chunking (Stop Orphan Chunks):** Why standalone chunks like *"Revenue grew 12%"* disappear from retrieval unless you prepend document & section headers.
