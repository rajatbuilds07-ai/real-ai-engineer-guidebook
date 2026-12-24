# Day 24 — Temperature, Top-P, Seed & The Determinism Myth in Production

Setting `temperature=0` lowers sampling randomness, yet cloud LLM APIs can still return subtle variations across identical requests due to dynamic batching, floating-point rounding order, and sparse Mixture-of-Experts (`MoE`) routing.

## Key Engineering Takeaways

1. **Pin Exact Dated Snapshots:** Never rely on floating `-latest` aliases in production pipelines.
2. **Enforce Schemas & Canonical Post-Processing:** Validate strict Pydantic/Enum contracts and normalize whitespace, casing, and slugs in Python rather than relying on bit-exact string equality.
3. **Run Repeated Regression Checks:** Test critical structured pipelines across multiple calls instead of assuming `temp=0` guarantees deterministic strings.

## Run the Demo

```bash
python day-24-temperature-determinism-myth/sampling_stability_test.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 25 — Streaming SSE & Perceived Latency (TTFT vs Total Generation Time)**
