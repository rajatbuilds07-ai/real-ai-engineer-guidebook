# Day 12 — Grounded Citations & Refusal Rules ('I Don't Know' Beats Guessing)

LLMs are trained to be helpful. When your retriever returns weak or irrelevant chunks, the model fills the missing gaps using pre-training weights instead of staying silent—producing confident, fluent answers that look like official company policy.

## Key Engineering Takeaways

1. **Gate 1 — Pre-LLM Retrieval Score Cutoff:** Check the top reranker confidence score *before* calling the LLM. If `top_score < 0.70`, skip generation completely (`$0` LLM cost) and return a clean refusal fallback.
2. **Gate 2 — Mandatory `[chunk_id]` + Verbatim Quote Schema:** Require every factual claim to emit its exact source `chunk_id` and substring `exact_quote` via structured output.
3. **Code-Level Citation Verification:** Never assume the LLM cited real chunks—verify in Python that every `chunk_id` exists in the retrieved list and that the quoted text actually appears inside that chunk.

## Run the Demo

From the repository root (zero external installs required):

```bash
python day-12-citations-and-refusal/grounded_citation_gate.py
```

## Next Episode

**Day 13 — Semantic Routing for RAG: When NOT to Hit the Vector DB:** Classify user intent with lightweight vector route anchors so `"Hi"` or live SQL metrics skip unnecessary 300ms vector DB lookups.
