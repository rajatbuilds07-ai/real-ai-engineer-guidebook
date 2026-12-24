# Day 19 — Evaluating Faithfulness & Context Precision (Automated RAG Evals)

Even when your retriever pulls the exact right document, frontier models can still blend retrieved facts with outdated training memory—smuggling silent hallucinations into fluent answers. Automated faithfulness evals split answers into atomic claims and verify every claim against retrieved chunks.

## Key Engineering Takeaways

1. **Decompose Into Atomic Claims:** Split each generated response into individual verifiable statements and reject any unsupported claim.
2. **Check Context Precision Alongside Faithfulness:** Measure how much of the retrieved top-K context was useful vs noise so chunking and reranking stay tight.
3. **Gate Production Releases:** Enforce automated retrieval + faithfulness checks together in CI before shipping prompt or model updates.

## Run the Demo

```bash
python day-19-rag-faithfulness-evals/faithfulness_checker.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 20 — End-to-End Production RAG Blueprint (Layer 2 Master Architecture)**
