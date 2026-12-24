# Day 18 — Evaluating Retrieval Separately: Recall@K, MRR & NDCG

When a RAG bot gives a wrong answer, editing the system prompt for hours fails if the retriever never returned the right chunk in the first place. Evaluate retrieval independently using a golden `(query -> relevant doc IDs)` set before touching generation.

## Key Engineering Takeaways

1. **Isolate Retrieval From Generation:** Every chunk-size or search change without retrieval metrics is pure guesswork.
2. **Measure `Recall@K` First:** Verify whether the right document ID actually landed inside the top `K` (`5` or `10`) chunks—low recall means fix chunking or hybrid search, not prompts.
3. **Use `MRR` & `NDCG@K` for Ranking Quality:** Confirm whether relevant evidence sits at rank 1 or buried at rank 10 where LLM attention drops.

## Run the Demo

```bash
python day-18-retrieval-eval-metrics/retrieval_metrics_eval.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 19 — Evaluating Faithfulness & Context Precision (Automated RAG Evals)**
