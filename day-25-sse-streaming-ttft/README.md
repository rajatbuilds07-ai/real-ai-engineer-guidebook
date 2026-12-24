# Day 25 — Streaming SSE & Perceived Latency (TTFT vs Total Generation Time)

Waiting 6 seconds for a full blocking JSON completion makes users abandon tabs—even though the LLM already generated its first words in ~300–500ms. Server-Sent Events (`SSE`) make AI apps feel instant without changing model speed.

## Key Engineering Takeaways

1. **Optimize Time-to-First-Token (`TTFT`):** Stream `text/event-stream` deltas token by token so users see immediate progress under 500ms.
2. **Stream Summary-First or Partial Deltas:** Render human-readable progress live instead of hiding behind a 6-second blank loading spinner.
3. **Validate Complete Schema Before Actions:** Only commit state changes or tool calls after the full final payload passes strict validation on stream end.

## Run the Demo

```bash
python day-25-sse-streaming-ttft/sse_stream_demo.py
```

Zero external dependencies (Python standard library only).

## Next Episode

**Day 26 — Async LLM Pipelines: asyncio.gather, Semaphores & Rate Limits**
