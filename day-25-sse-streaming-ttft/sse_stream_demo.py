# Run from repo root: python day-25-sse-streaming-ttft/sse_stream_demo.py
"""Day 25 — Streaming SSE & Perceived Latency (TTFT vs Total Generation Time).

Zero external dependencies (Python standard library only).
Demonstrates async Server-Sent Events (`text/event-stream`) streaming with early
delta rendering and final strict JSON schema validation before state mutation.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator

SCALE = 0.05


def sse_event(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def stream_llm_sse() -> AsyncIterator[str]:
    summary_tokens = ["Root cause: ", "upstream ", "DB pool ", "exhausted."]
    for tok in summary_tokens:
        await asyncio.sleep(0.09 * SCALE)
        yield sse_event("delta", {"text": tok})

    await asyncio.sleep(0.10 * SCALE)
    final_payload = {"action": "scale_pool", "pool_size": 32, "verified": True}
    yield sse_event("done", {"final_json": json.dumps(final_payload)})


async def run_stream_demo() -> None:
    t0 = time.perf_counter()
    first_token_ms: float | None = None
    rendered_text: list[str] = []
    validated_action: dict[str, object] | None = None

    async for frame in stream_llm_sse():
        lines = frame.strip().splitlines()
        ev_type = lines[0].replace("event: ", "")
        payload = json.loads(lines[1].replace("data: ", ""))
        if ev_type == "delta":
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - t0) * 1000 / SCALE
            rendered_text.append(str(payload["text"]))
        elif ev_type == "done":
            # Validate complete JSON contract strictly AFTER stream terminates
            parsed = json.loads(str(payload["final_json"]))
            assert parsed.get("verified") is True and isinstance(parsed.get("pool_size"), int)
            validated_action = parsed

    total_ms = (time.perf_counter() - t0) * 1000 / SCALE
    print("=" * 72)
    print("DAY 25 — SSE STREAMING & TTFT UX DEMO")
    print("=" * 72)
    print(f"Blocking Wait Equivalent : {total_ms:.0f} ms blank spinner")
    print(f"SSE Time-to-First-Token  : {first_token_ms:.0f} ms (text visible immediately)")
    print(f"Streamed UI Summary      : {''.join(rendered_text)}")
    print(f"Validated Final Action   : {validated_action}")
    assert first_token_ms is not None and first_token_ms < total_ms
    print("\nVERDICT: 200 OK — Stream early deltas for <500ms TTFT, validate complete schema before executing actions.")


if __name__ == "__main__":
    asyncio.run(run_stream_demo())
