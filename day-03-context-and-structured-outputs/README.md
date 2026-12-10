# Day 03 — Controlling Context & Enforcing Structured Outputs

Prompting an LLM with *"Reply ONLY in JSON"* is a **request**, not a **guarantee**. In production systems, unvalidated text and unbounded chat history break downstream parsers and crowd out critical instructions.

## Key Engineering Takeaways

1. **Bound Your Context Window**
   - **Sliding Window:** Keep only the most recent `N` messages and drop older turns.
   - **Summarization:** Periodically compress older conversation history into a concise summary block so system instructions stay intact.
2. **Enforce a Schema (Don't Rely on Prompting Alone)**
   - Define strict types and allowed values using **Pydantic** (`BaseModel`, `Literal`, bounds) and enforce structured outputs / JSON Schema at the model boundary.
3. **Validate & Retry**
   - Validate every response (`model_validate`) and wrap failures in a bounded retry loop so transient formatting/type errors never crash the app.

## Run the Demo

```bash
python day-03-context-and-structured-outputs/structured_output_demo.py
