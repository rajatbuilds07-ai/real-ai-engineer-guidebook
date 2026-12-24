# Day 23 — Prompt & Prefix Caching: Cutting Repeated Context Bills by 50–90%

Placing `timestamp` or `user_id` at line 1 of your system prompt silently invalidates LLM prefix caching (`0%` hit rate) and doubles input token spend across consecutive requests.

## Key Engineering Takeaways

1. **Byte-Exact Prefix Matching:** APIs and serving engines only reuse cached KV prefixes when the leading token prefix matches identically across requests.
2. **Static First, Dynamic Last:** Place fixed system instructions, tool schemas, and shared docs at the top; append `user_id`, timestamps, and queries strictly at the bottom.
3. **Measure Eligible Cache Hits:** Reordering prompt segments cuts both repeated input token bills and `TTFT` latency significantly depending on provider cache rules.

## Run the Demo

```bash
python day-23-prefix-caching/prefix_cache_ordering.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 24 — Temperature, Top-P, Seed & The Determinism Myth in Production**
