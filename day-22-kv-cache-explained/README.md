# Day 22 — Attention & KV-Cache Explained: Why Long Context Explodes VRAM & Cost

Passing 100K-token prompts makes GPU VRAM and serving bills spike sharply even when the request runs smoothly at 4K context. Without KV-Caching, self-attention would recompute `O(N^2)` projections on every token; with it, stored Key/Value tensors scale linearly with sequence length and concurrent batch size.

## Key Engineering Takeaways

1. **KV-Cache Eliminates `O(N^2)` Recomputation:** Storing past `K` and `V` vectors per layer lets each new token compute only its `Q` projection and attend fast over cached state.
2. **VRAM Scales With `seq_len * batch * layers`:** Concurrent long-context requests rapidly exhaust HBM memory, forcing smaller batch sizes or throttling.
3. **Budget Context Intentionally:** Retrieve sharp focused context instead of blindly stuffing 100K tokens into every call.

## Run the Demo

```bash
python day-22-kv-cache-explained/kv_cache_memory_calc.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 23 — Prompt & Prefix Caching: Cutting Repeated Context Bills by 50–90%**
