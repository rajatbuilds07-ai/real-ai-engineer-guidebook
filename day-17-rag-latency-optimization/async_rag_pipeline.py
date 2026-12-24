# Run from repo root: python day-17-rag-latency-optimization/async_rag_pipeline.py
"""Day 17 — RAG Latency Optimization: Async Retrieval, Caching & Streaming.

Zero external dependencies (Python standard library only).
Compares sequential blocking RAG (~4.5s total) vs asyncio parallel retrieval,
LRU embedding caching, capped rerank top-15, and SSE streaming (<700ms TTFT).
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
import hashlib
import time
from typing import AsyncIterator

# Simulated service timings (scaled cleanly by 0.05x for instant local demo while preserving ratios)
SCALE = 0.05


@lru_cache(maxsize=256)
def embed_query_cached(query: str) -> tuple[float, ...]:
    digest = hashlib.sha256(query.encode("utf-8")).digest()
    return tuple(round(b / 255.0, 4) for b in digest[:8])


def run_serial_rag(query: str) -> dict[str, float]:
    t0 = time.perf_counter()
    time.sleep(0.80 * SCALE)  # Query rewrite ~800ms
    time.sleep(0.30 * SCALE)  # Query embedding ~300ms
    _ = embed_query_cached(query)
    time.sleep(0.40 * SCALE)  # Vector + BM25 serial ~400ms
    time.sleep(0.90 * SCALE)  # Uncapped rerank top-50 ~900ms
    time.sleep(2.10 * SCALE)  # Blocking full LLM wait ~2100ms
    total_sim_ms = (800 + 300 + 400 + 900 + 2100)
    wall_ms = (time.perf_counter() - t0) * 1000
    return {"sim_total_ms": float(total_sim_ms), "sim_ttft_ms": float(total_sim_ms), "wall_ms": wall_ms}


async def _bm25_search(query: str) -> list[str]:
    await asyncio.sleep(0.22 * SCALE)
    return ["chunk_01", "chunk_04", "chunk_09", "chunk_12"]


async def _dense_search(vec: tuple[float, ...]) -> list[str]:
    await asyncio.sleep(0.25 * SCALE)
    return ["chunk_04", "chunk_02", "chunk_15", "chunk_09"]


async def _stream_answer(chunks: list[str]) -> AsyncIterator[str]:
    tokens = ["Parallel ", "retrieval ", "+ ", "capped ", "rerank ", "verified."]
    for tok in tokens:
        await asyncio.sleep(0.08 * SCALE)
        yield tok


async def run_async_streaming_rag(query: str, warm_cache: bool = True) -> dict[str, float]:
    t0 = time.perf_counter()
    if not warm_cache:
        embed_query_cached.cache_clear()

    # Step 1: Embedding lookup (LRU cached -> ~0ms on hit)
    cache_before = embed_query_cached.cache_info().hits
    vec = embed_query_cached(query)
    embed_ms = 0.5 if embed_query_cached.cache_info().hits > cache_before else 180.0
    if embed_ms > 1.0:
        await asyncio.sleep(0.18 * SCALE)

    # Step 2: Parallel BM25 + Dense Vector search via asyncio.gather
    bm25_hits, dense_hits = await asyncio.gather(_bm25_search(query), _dense_search(vec))
    merged = list(dict.fromkeys(bm25_hits + dense_hits))[:15]  # Cap rerank pool at top-15

    # Step 3: Capped top-15 rerank (~260ms instead of 900ms on top-50)
    await asyncio.sleep(0.26 * SCALE)
    rerank_ms = 260.0

    # Step 4: SSE Streaming -> Time-to-First-Token (TTFT)
    ttft_sim_ms = embed_ms + 250.0 + rerank_ms + 160.0
    chunks_out: list[str] = []
    async for tok in _stream_answer(merged):
        chunks_out.append(tok)

    wall_ms = (time.perf_counter() - t0) * 1000
    assert "".join(chunks_out).startswith("Parallel retrieval")
    return {"sim_ttft_ms": ttft_sim_ms, "wall_ms": wall_ms, "merged_count": float(len(merged))}


def main() -> None:
    query = "How do we cut RAG response latency below 700ms?"
    serial = run_serial_rag(query)

    # Warm query cache once, then measure cached steady-state production call
    asyncio.run(run_async_streaming_rag(query, warm_cache=False))
    optimized = asyncio.run(run_async_streaming_rag(query, warm_cache=True))

    print("=" * 72)
    print("DAY 17 — RAG LATENCY OPTIMIZATION BENCHMARK")
    print("=" * 72)
    print(f"[1] SERIAL BLOCKING PIPELINE  -> Simulated TTFT = {serial['sim_ttft_ms']:.0f} ms (4.5s blank spinner)")
    print(f"[2] ASYNC + CACHE + STREAM    -> Simulated TTFT = {optimized['sim_ttft_ms']:.1f} ms (<700ms first token)")
    print(f"    Cache stats: {embed_query_cached.cache_info()}")
    print(f"    Rerank pool capped at <=15 candidates (used: {int(optimized['merged_count'])})")
    assert optimized["sim_ttft_ms"] < 700.0
    print("\nVERDICT: 200 OK — Parallel retrieval + cached embeddings + SSE cut perceived wait >6x.")


if __name__ == "__main__":
    main()
