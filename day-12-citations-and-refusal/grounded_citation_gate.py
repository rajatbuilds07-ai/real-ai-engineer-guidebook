# Run from repo root: python day-12-citations-and-refusal/grounded_citation_gate.py
"""
Day 12 — Grounded Citations & Refusal Rules ('I Don't Know' Beats Guessing)
100-Day AI Engineer Series (@rajatbuilds.ai)

Demonstrates using pure Python stdlib:
1. Why RLHF-trained LLMs guess from pre-training weights when chunks have weak scores.
2. Gate 1 — Pre-LLM Retrieval Score Cutoff: skip the LLM completely & return clean fallback below 0.70.
3. Gate 2 — Mandatory [chunk_id] + exact_quote schema & Python verification against retrieved chunks.
4. Safe refusal beats hallucination ("No citation, no claim").
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    rerank_score: float
    text: str


@dataclass(frozen=True)
class CitedClaim:
    claim: str
    chunk_id: str
    exact_quote: str


@dataclass(frozen=True)
class GuardedResponse:
    status: str  # "ANSWERED" | "REFUSED_LOW_CONFIDENCE" | "BLOCKED_UNGROUNDED"
    answer: str
    citations: tuple[CitedClaim, ...]


MIN_RERANKER_THRESHOLD = 0.70
SAFE_REFUSAL_MSG = "I don't know based on the provided company documents."


def gate_1_score_cutoff(
    chunks: list[RetrievedChunk], threshold: float = MIN_RERANKER_THRESHOLD
) -> tuple[bool, float]:
    """Gate 1: Inspect top reranker score BEFORE calling the LLM."""
    if not chunks:
        return False, 0.0
    top_score = max(c.rerank_score for c in chunks)
    return top_score >= threshold, top_score


def gate_2_verify_citations(
    claims: list[CitedClaim], retrieved: list[RetrievedChunk]
) -> tuple[bool, list[str]]:
    """Gate 2: Verify every cited [chunk_id] and quote actually exist in retrieved chunks."""
    by_id = {c.chunk_id: c.text for c in retrieved}
    errors: list[str] = []
    if not claims:
        return False, ["No factual claims/citations provided."]
    for idx, c in enumerate(claims, start=1):
        if c.chunk_id not in by_id:
            errors.append(f"Claim #{idx}: cited chunk_id={c.chunk_id!r} not in retrieved list!")
        elif not c.exact_quote or c.exact_quote not in by_id[c.chunk_id]:
            errors.append(
                f"Claim #{idx}: quote {c.exact_quote!r} missing verbatim from {c.chunk_id}!"
            )
    return len(errors) == 0, errors


def run_grounded_pipeline(
    query: str,
    retrieved: list[RetrievedChunk],
    simulated_llm_claims: list[CitedClaim] | None = None,
) -> GuardedResponse:
    print(f'\nQuery: "{query}"')
    ok_score, top_score = gate_1_score_cutoff(retrieved)
    print(f"  Gate 1 (top_score={top_score:.2f} vs cutoff={MIN_RERANKER_THRESHOLD:.2f}): ", end="")

    if not ok_score:
        print("BELOW THRESHOLD -> SKIP LLM CALL ($0) & REFUSE [SAFE]")
        return GuardedResponse(
            status="REFUSED_LOW_CONFIDENCE",
            answer=SAFE_REFUSAL_MSG,
            citations=(),
        )

    print("PASS -> Invoke structured LLM")
    claims = simulated_llm_claims or []
    ok_cite, errs = gate_2_verify_citations(claims, retrieved)
    if not ok_cite:
        for e in errs:
            print(f"  Gate 2 BLOCKED: {e}")
        return GuardedResponse(
            status="BLOCKED_UNGROUNDED",
            answer=SAFE_REFUSAL_MSG,
            citations=(),
        )

    print(f"  Gate 2 PASS: All {len(claims)} citation(s) verified in retrieved chunks [OK]")
    formatted = " ".join(f"{c.claim} [{c.chunk_id}]" for c in claims)
    return GuardedResponse(
        status="ANSWERED",
        answer=formatted,
        citations=tuple(claims),
    )


def main() -> None:
    # Scenario 1: Weak chunks -> Gate 1 skips LLM & prevents pre-training guess
    print("=== Scenario 1: Docs Lack Answer (Weak Chunks -> Gate 1 Refusal) ===")
    weak_chunks = [
        RetrievedChunk("chunk_42", 0.21, "Welcome to our About Us overview page."),
        RetrievedChunk("chunk_89", 0.18, "Contact sales@acme.example for enterprise billing."),
    ]
    r1 = run_grounded_pipeline("What is the 48h refund SLA penalty?", weak_chunks)
    print(f"  Final Output ({r1.status}): {r1.answer}")

    # Scenario 2: Strong retrieval, but LLM hallucinates a non-existent chunk_id
    print("\n=== Scenario 2: Invented [chunk_id] Citation Blocked by Gate 2 ===")
    strong_chunks = [
        RetrievedChunk(
            "policy_c14",
            0.91,
            "Service credits of 10% apply when downtime exceeds 4 hours in a billing month.",
        ),
        RetrievedChunk(
            "policy_c19",
            0.84,
            "Enterprise tickets receive a 15-minute P1 initial response SLA.",
        ),
    ]
    bad_llm_claims = [
        CitedClaim(
            claim="Customers receive a 100% instant refund after 2 hours.",
            chunk_id="policy_c99",  # hallucinated ID!
            exact_quote="100% instant refund after 2 hours",
        )
    ]
    r2 = run_grounded_pipeline("When do SLA service credits trigger?", strong_chunks, bad_llm_claims)
    print(f"  Final Output ({r2.status}): {r2.answer}")

    # Scenario 3: Valid grounded claim + exact retrieved chunk_id + verbatim quote
    print("\n=== Scenario 3: Valid Grounded Answer With Verified [chunk_id] ===")
    valid_claims = [
        CitedClaim(
            claim="A 10% service credit triggers when downtime exceeds 4 hours in a month.",
            chunk_id="policy_c14",
            exact_quote="Service credits of 10% apply when downtime exceeds 4 hours",
        )
    ]
    r3 = run_grounded_pipeline("When do SLA service credits trigger?", strong_chunks, valid_claims)
    print(f"  Final Output ({r3.status}): {r3.answer}")


if __name__ == "__main__":
    main()
