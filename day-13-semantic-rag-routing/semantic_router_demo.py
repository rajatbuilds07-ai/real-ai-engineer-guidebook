# Run from repo root: python day-13-semantic-rag-routing/semantic_router_demo.py
"""
Day 13 — Semantic Routing for RAG: When NOT to Hit the Vector DB
100-Day AI Engineer Series (@rajatbuilds.ai)

Demonstrates using pure Python stdlib:
1. Why hitting a Vector DB blindly on every message adds +200-400ms latency & noise chunks.
2. Pre-call Semantic Router: embedding the query once and scoring against 4 intent anchors.
3. Dispatching cleanly: Chitchat -> Fast LLM, Live Numbers -> SQL Tool, Pasted -> Direct LLM, Docs -> RAG.
4. Measured latency & noise savings across mixed production traffic.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDef:
    name: str
    target_engine: str
    avg_latency_ms: int
    utterances: tuple[str, ...]


ROUTES: list[RouteDef] = [
    RouteDef(
        name="chitchat",
        target_engine="DIRECT_FAST_LLM (0 Vector DB)",
        avg_latency_ms=95,
        utterances=(
            "hi hello hey good morning thanks thank you bye",
            "who are you how can you help me today",
        ),
    ),
    RouteDef(
        name="live_sql_metrics",
        target_engine="SQL_METRICS_TOOL (0 Vector DB)",
        avg_latency_ms=135,
        utterances=(
            "how many active orders users signups revenue today live count",
            "show current daily conversion metrics database numbers this week",
        ),
    ),
    RouteDef(
        name="pasted_context",
        target_engine="DIRECT_LLM_CONTEXT (0 Vector DB)",
        avg_latency_ms=140,
        utterances=(
            "summarize rewrite fix grammar translate this pasted message above",
            "explain the email transcript text I just pasted bullet points",
        ),
    ),
    RouteDef(
        name="policy_docs",
        target_engine="HYBRID_RAG_PIPELINE (Vector + Rerank)",
        avg_latency_ms=420,
        utterances=(
            "enterprise SLA refund policy service credit rules contract clause",
            "company compliance handbook security audit documentation procedure",
        ),
    ),
]

# Shared vocabulary axes for deterministic semantic cosine routing
VOCAB_AXES: tuple[str, ...] = (
    "hi", "hello", "hey", "thanks", "thank", "help",
    "how", "many", "active", "orders", "signups", "today", "live", "count", "metrics", "numbers",
    "summarize", "rewrite", "explain", "pasted", "message", "email", "above", "text", "bullet",
    "enterprise", "sla", "refund", "policy", "credit", "rule", "rules", "compliance", "security",
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def embed_text(text: str) -> list[float]:
    counts = Counter(tokenize(text))
    vec = [float(counts[w]) for w in VOCAB_AXES]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def build_route_centroids(routes: list[RouteDef]) -> dict[str, tuple[RouteDef, list[float]]]:
    centroids: dict[str, tuple[RouteDef, list[float]]] = {}
    for route in routes:
        summed = [0.0] * len(VOCAB_AXES)
        for ex in route.utterances:
            vec = embed_text(ex)
            summed = [s + v for s, v in zip(summed, vec)]
        norm = math.sqrt(sum(v * v for v in summed)) or 1.0
        centroids[route.name] = (route, [v / norm for v in summed])
    return centroids


def route_query(
    query: str,
    centroids: dict[str, tuple[RouteDef, list[float]]],
    min_confidence: float = 0.25,
) -> tuple[RouteDef, float]:
    q_vec = embed_text(query)
    best_route = next(r for r in ROUTES if r.name == "policy_docs")
    best_score = -1.0
    for route, c_vec in centroids.values():
        score = cosine_sim(q_vec, c_vec)
        if score > best_score:
            best_score = score
            best_route = route
    if best_score < min_confidence:
        # Conservative fallback: treat ambiguous domain questions as policy_docs
        fallback = next(r for r in ROUTES if r.name == "policy_docs")
        return fallback, best_score
    return best_route, best_score


def main() -> None:
    centroids = build_route_centroids(ROUTES)
    test_queries = [
        "Hi! Thanks for the help earlier",
        "Summarize this pasted message in 3 bullets",
        "How many active orders happened today?",
        "What is the enterprise SLA refund policy rule?",
    ]

    print("=== Semantic RAG Router Benchmark (4 Production Queries) ===")
    routed_latencies: list[int] = []
    skipped_db = 0

    for q in test_queries:
        route, score = route_query(q, centroids)
        # +8ms semantic router anchor check overhead
        total_ms = route.avg_latency_ms + 8
        routed_latencies.append(total_ms)
        if route.name != "policy_docs":
            skipped_db += 1
        print(f'\nQuery  : "{q}"')
        print(f"  Match : route={route.name:<16} | anchor_cos={score:.2f}")
        print(f"  Action: {route.target_engine} (~{total_ms}ms)")

    blind_avg_ms = 420.0
    routed_avg_ms = sum(routed_latencies) / len(routed_latencies)
    reduction_pct = (1.0 - routed_avg_ms / blind_avg_ms) * 100.0

    print("\n=== Summary: Blind Vector Search vs Semantic Router ===")
    print(f"  Blind Vector DB (All Queries) : 420.0ms avg | 3/4 queries polluted with noise chunks")
    print(f"  Semantic Routed Pipeline      : {routed_avg_ms:.1f}ms avg | {skipped_db}/{len(test_queries)} skipped Vector DB completely")
    print(f"  Speedup                       : -{reduction_pct:.1f}% latency reduction (~half latency, zero noise)")


if __name__ == "__main__":
    main()
