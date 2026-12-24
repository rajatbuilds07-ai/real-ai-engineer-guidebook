# Run from repo root: python day-23-prefix-caching/prefix_cache_ordering.py
"""Day 23 — Prompt & Prefix Caching: Cutting Repeated Context Bills by 50-90%.

Zero external dependencies (Python standard library only).
Demonstrates how placing dynamic timestamps/user IDs at line 1 breaks byte-level
prefix cache reuse (0% hit), whereas Static First -> Dynamic Last preserves reuse.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestTrace:
    user_id: str
    timestamp: str
    question: str


SYSTEM_INSTRUCTIONS = "SYSTEM: You are a senior SRE assistant. Follow strict JSON output rules. " * 40
TOOL_SCHEMAS = "TOOLS: [search_docs, check_sla, open_incident]. " * 40


def build_prompt_bad(req: RequestTrace) -> str:
    # TRAP: Dynamic timestamp & user_id sit at byte 0 -> invalidates entire prefix every call!
    return f"TIME={req.timestamp} USER={req.user_id}\n{SYSTEM_INSTRUCTIONS}\n{TOOL_SCHEMAS}\nQ: {req.question}"


def build_prompt_good(req: RequestTrace) -> str:
    # FIX: Static system + tools stay byte-identical at the start; dynamic fields go LAST.
    return f"{SYSTEM_INSTRUCTIONS}\n{TOOL_SCHEMAS}\nTIME={req.timestamp} USER={req.user_id}\nQ: {req.question}"


def common_prefix_chars(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    for idx in range(limit):
        if a[idx] != b[idx]:
            return idx
    return limit


def estimate_cost_usd(total_tokens: int, cached_tokens: int, input_per_1m: float = 2.0, cache_discount: float = 0.25) -> float:
    uncached = total_tokens - cached_tokens
    return (uncached * input_per_1m + cached_tokens * input_per_1m * cache_discount) / 1_000_000


def main() -> None:
    r1 = RequestTrace("u_101", "2026-12-24T15:00:01Z", "Why did checkout fail?")
    r2 = RequestTrace("u_204", "2026-12-24T15:00:09Z", "Why did webhook timeout?")

    bad_1, bad_2 = build_prompt_bad(r1), build_prompt_bad(r2)
    good_1, good_2 = build_prompt_good(r1), build_prompt_good(r2)

    bad_match = common_prefix_chars(bad_1, bad_2) / len(bad_2)
    good_match = common_prefix_chars(good_1, good_2) / len(good_2)

    # Cost across 1,000 calls with 10K static tokens + 200 dynamic tokens
    uncached_bill = 1000 * estimate_cost_usd(10_200, cached_tokens=0)
    cached_bill = estimate_cost_usd(10_200, 0) + 999 * estimate_cost_usd(10_200, cached_tokens=10_000)

    print("=" * 72)
    print("DAY 23 — PROMPT & PREFIX CACHING ORDER CHECKER")
    print("=" * 72)
    print(f"[Bad Order  - Dynamic First] Shared prefix = {bad_match * 100:.1f}% (0% KV reuse)")
    print(f"[Good Order - Static First ] Shared prefix = {good_match * 100:.1f}% (eligible for prefix cache)")
    print(f"1,000 Calls Input Bill: No Cache=${uncached_bill:.2f} vs Cached=${cached_bill:.2f} "
          f"({(1 - cached_bill / uncached_bill) * 100:.1f}% savings)")

    assert bad_match < 0.01 and good_match > 0.95
    print("\nVERDICT: 200 OK — Keep static instructions/tools/docs first and append dynamic metadata last.")


if __name__ == "__main__":
    main()
