# Run from repo root: python day-18-retrieval-eval-metrics/retrieval_metrics_eval.py
"""Day 18 — Evaluating Retrieval Separately: Recall@K, MRR & NDCG.

Zero external dependencies (Python standard library only).
Evaluates a golden (query -> relevant doc IDs) dataset with Recall@K, Mean
Reciprocal Rank (MRR), and NDCG@K before touching the LLM prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EvalCase:
    query: str
    relevant_grades: dict[str, int]  # doc_id -> graded relevance (1=partial, 2=exact)
    vector_only_ranked: list[str]
    hybrid_reranked: list[str]


GOLDEN_SET: list[EvalCase] = [
    EvalCase(
        query="ERR-4092 payment webhook retry limit",
        relevant_grades={"doc_err_4092": 2, "doc_retry_policy": 1},
        vector_only_ranked=["doc_billing_faq", "doc_webhook_intro", "doc_api_keys", "doc_err_4092", "doc_logs"],
        hybrid_reranked=["doc_err_4092", "doc_retry_policy", "doc_webhook_intro", "doc_billing_faq", "doc_logs"],
    ),
    EvalCase(
        query="Q4 refund SLA for enterprise annual plan",
        relevant_grades={"doc_enterprise_sla": 2},
        vector_only_ranked=["doc_pricing_2025", "doc_starter_faq", "doc_cancel_guide", "doc_billing_faq", "doc_terms"],
        hybrid_reranked=["doc_enterprise_sla", "doc_terms", "doc_pricing_2025", "doc_billing_faq", "doc_cancel_guide"],
    ),
    EvalCase(
        query="Tenant B SOC2 encryption key rotation schedule",
        relevant_grades={"doc_sec_rotation": 2, "doc_soc2_audit": 1},
        vector_only_ranked=["doc_soc2_audit", "doc_iam_guide", "doc_sec_rotation", "doc_vpc", "doc_audit"],
        hybrid_reranked=["doc_sec_rotation", "doc_soc2_audit", "doc_iam_guide", "doc_vpc", "doc_audit"],
    ),
]


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: list[str], grades: dict[str, int], k: int = 5) -> float:
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        rel = grades.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 1)

    ideal_rels = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def score_retriever(mode: str, k: int = 5) -> tuple[float, float, float]:
    recalls, mrrs, ndcgs = [], [], []
    for case in GOLDEN_SET:
        ranked = case.vector_only_ranked if mode == "vector" else case.hybrid_reranked
        rel_ids = set(case.relevant_grades.keys())
        recalls.append(recall_at_k(ranked, rel_ids, k=k))
        mrrs.append(reciprocal_rank(ranked, rel_ids))
        ndcgs.append(ndcg_at_k(ranked, case.relevant_grades, k=k))
    n = len(GOLDEN_SET)
    return sum(recalls) / n, sum(mrrs) / n, sum(ndcgs) / n


def main() -> None:
    vec_r, vec_mrr, vec_ndcg = score_retriever("vector", k=5)
    hyb_r, hyb_mrr, hyb_ndcg = score_retriever("hybrid", k=5)

    print("=" * 72)
    print("DAY 18 — ISOLATED RETRIEVAL EVALUATION (Recall@5, MRR, NDCG@5)")
    print("=" * 72)
    print(f"Vector-Only Baseline : Recall@5={vec_r:.3f} | MRR={vec_mrr:.3f} | NDCG@5={vec_ndcg:.3f}")
    print(f"Hybrid + Reranker    : Recall@5={hyb_r:.3f} | MRR={hyb_mrr:.3f} | NDCG@5={hyb_ndcg:.3f}")

    assert hyb_r > vec_r and hyb_mrr > vec_mrr and hyb_ndcg > vec_ndcg
    print("\nVERDICT: 200 OK — Measure retrieval alone first; never guess with prompt edits when evidence never arrived.")


if __name__ == "__main__":
    main()
