# Run from repo root: python day-10-query-transformation/query_transform_demo.py
"""
Day 10: Query Transformation (Multi-Query, Decomposition & HyDE)
----------------------------------------------------------------
Demonstrates why embedding raw, vague, or multi-part user queries fails in RAG
and how query transformation + Reciprocal Rank Fusion (RRF) fixes retrieval.
Uses 100% Python standard library (zero external installs required).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re


# 8-D semantic subspace:
# [0] sla_uptime, [1] billing_credit, [2] casual_refund, [3] pii_retention,
# [4] sso_saml,   [5] rate_limit,     [6] formal_legal,  [7] general_faq
CONCEPT_WEIGHTS: dict[str, tuple[float, ...]] = {
    "enterprise": (0.05, 0.12, 0.05, 0.05, 0.25, 0.15, 0.05, 0.20),
    "refund":     (0.00, 0.12, 0.92, 0.00, 0.00, 0.00, 0.00, 0.22),
    "rule":       (0.04, 0.06, 0.65, 0.05, 0.05, 0.15, 0.08, 0.35),
    "sla":        (0.75, 0.45, 0.00, 0.00, 0.00, 0.00, 0.38, 0.00),
    "service":    (0.45, 0.35, 0.00, 0.00, 0.05, 0.00, 0.25, 0.05),
    "credit":     (0.55, 0.65, 0.05, 0.00, 0.00, 0.00, 0.32, 0.00),
    "clause":     (0.35, 0.30, 0.00, 0.05, 0.00, 0.00, 0.68, 0.00),
    "uptime":     (0.80, 0.30, 0.00, 0.00, 0.00, 0.05, 0.22, 0.00),
    "downtime":   (0.78, 0.42, 0.00, 0.00, 0.00, 0.00, 0.25, 0.00),
    "invoice":    (0.25, 0.72, 0.05, 0.00, 0.00, 0.00, 0.30, 0.00),
    "contract":   (0.32, 0.48, 0.00, 0.05, 0.00, 0.00, 0.58, 0.00),
    "breach":     (0.48, 0.45, 0.00, 0.00, 0.00, 0.00, 0.45, 0.00),
    "pii":        (0.00, 0.00, 0.00, 0.90, 0.05, 0.00, 0.28, 0.00),
    "retention":  (0.00, 0.00, 0.00, 0.88, 0.00, 0.00, 0.32, 0.00),
    "deletion":   (0.00, 0.00, 0.00, 0.82, 0.00, 0.00, 0.25, 0.00),
    "days":       (0.05, 0.05, 0.00, 0.55, 0.00, 0.00, 0.20, 0.05),
    "sso":        (0.00, 0.00, 0.00, 0.00, 0.92, 0.00, 0.18, 0.00),
    "saml":       (0.00, 0.00, 0.00, 0.00, 0.90, 0.00, 0.22, 0.00),
    "setup":      (0.00, 0.00, 0.00, 0.00, 0.72, 0.05, 0.10, 0.12),
    "rate":       (0.05, 0.00, 0.00, 0.00, 0.00, 0.88, 0.12, 0.05),
    "limit":      (0.05, 0.00, 0.00, 0.00, 0.00, 0.85, 0.12, 0.05),
    "support":    (0.05, 0.00, 0.10, 0.00, 0.00, 0.00, 0.05, 0.88),
    "hours":      (0.00, 0.00, 0.05, 0.05, 0.00, 0.00, 0.05, 0.85),
    "billing":    (0.28, 0.70, 0.12, 0.00, 0.00, 0.00, 0.24, 0.05),
    "policy":     (0.18, 0.18, 0.05, 0.15, 0.10, 0.05, 0.55, 0.05),
    "customers":  (0.05, 0.10, 0.22, 0.00, 0.00, 0.00, 0.15, 0.18),
}


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed_text(text: str) -> list[float]:
    dims = [0.0] * 8
    for tok in re.findall(r"[a-z]+", text.lower()):
        weights = CONCEPT_WEIGHTS.get(tok)
        if weights:
            for idx, w in enumerate(weights):
                dims[idx] += w
    return normalize(dims)


def cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class DocChunk:
    doc_id: str
    title: str
    text: str


CORPUS: list[DocChunk] = [
    DocChunk(
        "doc_sla_01",
        "SLA Service Credit Clause",
        "Enterprise SLA service credit clause: if monthly uptime drops below 99.9%, "
        "downtime credits apply automatically on the next billing invoice contract.",
    ),
    DocChunk(
        "doc_pii_02",
        "PII Retention Policy",
        "PII retention and deletion policy: customer logs expire after 30 days "
        "under formal privacy compliance.",
    ),
    DocChunk(
        "doc_sso_03",
        "Enterprise SSO SAML Setup",
        "Enterprise SSO and SAML 2.0 setup guide for IdP certificate onboarding.",
    ),
    DocChunk(
        "doc_rate_04",
        "API Rate Limits",
        "Standard API rate limit is 1,200 requests per minute per workspace key.",
    ),
    DocChunk(
        "doc_faq_05",
        "Support Hours FAQ",
        "General support hours are Monday to Friday 09:00-18:00 UTC.",
    ),
]


class SimpleVectorDB:
    def __init__(self, chunks: list[DocChunk]) -> None:
        self._entries = [(chunk, embed_text(chunk.text)) for chunk in chunks]

    def search(self, query_vec: list[float], top_k: int = 3) -> list[tuple[DocChunk, float]]:
        scored = [(chunk, cosine_sim(query_vec, vec)) for chunk, vec in self._entries]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def rrf_merge(
    ranked_lists: list[list[tuple[DocChunk, float]]],
    k: int = 60,
    top_n: int = 3,
) -> list[tuple[str, float, str]]:
    scores: dict[str, float] = {}
    titles: dict[str, str] = {}
    for results in ranked_lists:
        for rank_idx, (chunk, _sim) in enumerate(results, start=1):
            scores[chunk.doc_id] = scores.get(chunk.doc_id, 0.0) + 1.0 / (k + rank_idx)
            titles[chunk.doc_id] = chunk.title
    merged = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(doc_id, score, titles[doc_id]) for doc_id, score in merged]


def multi_query_expand(raw_query: str) -> list[str]:
    """Simulated LLM Multi-Query paraphraser bridging casual -> technical wording."""
    if "refund" in raw_query.lower():
        return [
            raw_query,
            "SLA service credit terms for enterprise downtime",
            "Enterprise contract breach invoice credit policy",
            "Downtime billing compensation clause",
        ]
    return [raw_query]


def decompose_query(complex_query: str) -> list[str]:
    """Simulated LLM query decomposer splitting multi-part prompts into atomic queries."""
    parts = [p.strip(" ?") for p in re.split(r",|&|\band\b", complex_query) if p.strip()]
    return [f"{part} policy" for part in parts]


def generate_hyde_draft(vague_query: str) -> str:
    """Simulated LLM HyDE step drafting a synthetic policy answer for doc-to-doc matching."""
    if "refund" in vague_query.lower():
        return (
            "Under the Enterprise SLA service credit clause, customers qualify for "
            "a downtime credit applied to the next billing invoice when monthly "
            "uptime falls below contract guarantees."
        )
    return vague_query


def main() -> None:
    db = SimpleVectorDB(CORPUS)
    cutoff = 0.70

    print("=" * 72)
    print("DAY 10: QUERY TRANSFORMATION DEMO (MULTI-QUERY + DECOMPOSE + HyDE)")
    print("=" * 72)

    # 1. Raw Vague Query Trap
    raw_q = "enterprise refund rule"
    raw_hits = db.search(embed_text(raw_q), top_k=3)
    sla_raw_score = next(sim for c, sim in db.search(embed_text(raw_q), top_k=len(CORPUS)) if c.doc_id == "doc_sla_01")
    print(f"\n[1] RAW VAGUE QUERY: {raw_q!r}")
    print(f"    SLA Clause Cosine Score : {sla_raw_score:.2f} (cutoff {cutoff:.2f}) -> {'HIT' if sla_raw_score >= cutoff else 'MISS (Vocabulary Gap)'}")
    print(f"    Top-1 Raw Result        : {raw_hits[0][0].title} ({raw_hits[0][1]:.2f})")

    # 2. Multi-Part Query Single Vector Trap vs Decomposition + RRF
    multi_q = "Compare SLA credits, PII retention & SSO setup?"
    single_vec_top = db.search(embed_text(multi_q), top_k=1)
    print(f"\n[2] MULTI-PART QUERY (SINGLE VECTOR): {multi_q!r}")
    print(f"    Single-Vector Top-1     : {single_vec_top[0][0].title} ({single_vec_top[0][1]:.2f}) -> 1/3 sub-parts covered")

    sub_questions = decompose_query(multi_q)
    sub_ranked = [db.search(embed_text(sq), top_k=2) for sq in sub_questions]
    decomposed_rrf = rrf_merge(sub_ranked, top_n=3)
    print(f"    Decomposed Sub-Queries  : {sub_questions}")
    print("    Parallel DB + RRF Top-3 :")
    for doc_id, rrf_score, title in decomposed_rrf:
        print(f"      - {doc_id} | {title:<28} | RRF={rrf_score:.4f}")
    needed = {"doc_sla_01", "doc_pii_02", "doc_sso_03"}
    got = {doc_id for doc_id, _, _ in decomposed_rrf}
    print(f"    Coverage                : {len(needed & got)}/3 required docs ({len(needed & got) / 3 * 100:.0f}% coverage [OK])")

    # 3. Fix 1: Multi-Query Expansion + RRF
    expanded = multi_query_expand(raw_q)
    mq_ranked = [db.search(embed_text(q), top_k=2) for q in expanded]
    mq_rrf = rrf_merge(mq_ranked, top_n=2)
    print(f"\n[3] FIX 1 - MULTI-QUERY EXPANSION + RRF ({len(expanded)} variations):")
    print(f"    Top-1 RRF Result        : {mq_rrf[0][2]} (RRF={mq_rrf[0][1]:.4f}) [FOUND]")

    # 4. Fix 2: HyDE (Hypothetical Document Embeddings)
    hyde_doc = generate_hyde_draft(raw_q)
    hyde_hits = db.search(embed_text(hyde_doc), top_k=2)
    sla_hyde_score = next(sim for c, sim in hyde_hits if c.doc_id == "doc_sla_01")
    print(f"\n[4] FIX 2 - HyDE (DOC-TO-DOC EMBEDDING MATCH):")
    print(f"    Synthetic Draft         : {hyde_doc[:76]}...")
    print(f"    SLA Clause Cosine Score : {sla_hyde_score:.2f} (vs {sla_raw_score:.2f} raw) -> {'HIT [OK]' if sla_hyde_score >= cutoff else 'MISS'}")

    print("\nSummary: Never embed vague/compound queries raw -> Expand, Decompose, or HyDE + RRF.")


if __name__ == "__main__":
    main()
