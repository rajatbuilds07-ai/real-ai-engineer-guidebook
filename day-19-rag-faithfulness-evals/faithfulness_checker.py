# Run from repo root: python day-19-rag-faithfulness-evals/faithfulness_checker.py
"""Day 19 — Evaluating Faithfulness & Context Precision (Automated RAG Evals).

Zero external dependencies (Python standard library only).
Splits generated answers into atomic claims, verifies each claim strictly against
retrieved chunks, and blocks subtle hallucinations even when relevant docs arrive.
"""

from __future__ import annotations

import re


def split_claims(answer: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"[.;]\s*", answer) if s.strip()]
    return parts


def _claim_tokens(text: str) -> set[str]:
    stop = {"the", "is", "are", "for", "and", "of", "to", "in", "a", "with", "within"}
    return {t for t in re.findall(r"[a-z0-9%$]+", text.lower()) if t not in stop}


def is_claim_supported(claim: str, retrieved_chunks: list[str]) -> bool:
    c_toks = _claim_tokens(claim)
    if not c_toks:
        return True
    for chunk in retrieved_chunks:
        d_toks = _claim_tokens(chunk)
        # Strict check: every numeric token in the claim MUST exist in the chunk
        claim_nums = {t for t in c_toks if any(ch.isdigit() for ch in t)}
        if not claim_nums.issubset(d_toks):
            continue
        overlap = len(c_toks & d_toks) / len(c_toks)
        if overlap >= 0.70:
            return True
    return False


def evaluate_response(
    answer: str,
    retrieved_chunks: list[str],
    relevant_chunk_flags: list[bool],
) -> dict[str, object]:
    claims = split_claims(answer)
    supported = [c for c in claims if is_claim_supported(c, retrieved_chunks)]
    unsupported = [c for c in claims if c not in supported]
    faithfulness = len(supported) / len(claims) if claims else 1.0
    context_precision = sum(1 for f in relevant_chunk_flags if f) / len(relevant_chunk_flags)
    passed = len(unsupported) == 0
    return {
        "claims_total": len(claims),
        "supported": supported,
        "unsupported": unsupported,
        "faithfulness": faithfulness,
        "context_precision": context_precision,
        "gate_pass": passed,
    }


def main() -> None:
    retrieved = [
        "Enterprise SLA guarantees 99.95% uptime and 15 minute incident response.",
        "Annual refunds apply within 30 days of initial invoice payment.",
        "Company holiday calendar for 2026 includes 12 regional holidays.",  # noise chunk
    ]
    flags = [True, True, False]

    # Case A: Right docs retrieved, but LLM smuggles an external hallucination ("24/7 phone hotline + $500 credit")
    bad_answer = (
        "Enterprise SLA guarantees 99.95% uptime. "
        "Annual refunds apply within 30 days. "
        "Customers also receive a $500 automatic credit via 24/7 phone hotline."
    )
    res_bad = evaluate_response(bad_answer, retrieved, flags)

    # Case B: Fully faithful answer strictly grounded in retrieved chunks
    good_answer = "Enterprise SLA guarantees 99.95% uptime. Annual refunds apply within 30 days."
    res_good = evaluate_response(good_answer, retrieved, flags)

    print("=" * 72)
    print("DAY 19 — FAITHFULNESS & CONTEXT PRECISION GATE")
    print("=" * 72)
    print(f"[Case A] Faithfulness={res_bad['faithfulness']:.2f} | Precision={res_bad['context_precision']:.2f} | PASS={res_bad['gate_pass']}")
    print(f"         Blocked unsupported claim: {res_bad['unsupported']}")
    print(f"[Case B] Faithfulness={res_good['faithfulness']:.2f} | Precision={res_good['context_precision']:.2f} | PASS={res_good['gate_pass']}")

    assert res_bad["gate_pass"] is False and len(res_bad["unsupported"]) == 1
    assert res_good["gate_pass"] is True and res_good["faithfulness"] == 1.0
    print("\nVERDICT: 200 OK — Any unsupported claim fails the gate even when relevant docs were retrieved.")


if __name__ == "__main__":
    main()
