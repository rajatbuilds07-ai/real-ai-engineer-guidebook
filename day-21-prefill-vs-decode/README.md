# Day 21 — How LLMs Generate Text: Prefill vs Decode & Memory Bandwidth

Sending a 10,000-token prompt often produces the first word in ~400ms, yet generating 500 output tokens can take ~8 seconds. Treating input tokens and output tokens as the same workload hides why LLM inference stalls during long generations.

## Key Engineering Takeaways

1. **Prefill Is Parallel & Compute-Bound:** The GPU processes all prompt tokens simultaneously in one forward pass, keeping Time-to-First-Token (`TTFT`) fast.
2. **Decode Is Sequential & Memory-Bandwidth-Bound:** Each output token requires loading full model weights + cached KV tensors from HBM one step at a time.
3. **Keep Output Budgets Tight:** Measure `TTFT` and `tokens/sec` separately and avoid forcing verbose JSON/prose when concise outputs cut decode latency directly.

## Run the Demo

```bash
python day-21-prefill-vs-decode/latency_profiler_sim.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 22 — Attention & KV-Cache Explained: Why Long Context Explodes VRAM & Cost**
