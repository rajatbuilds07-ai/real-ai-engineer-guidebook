"""
Day 05: Production RAG — Hybrid Search (BM25 + Vectors + RRF) & Cross-Encoder Reranking
Run from repo root: python day-05-hybrid-search-reranking/hybrid_rerank_demo.py
(Zero external dependencies — standard library only)
"""

import math
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str


CORPUS = [
    Chunk(
        "Doc-A",
        "API Error & Fix Playbook",
        "General fix steps for API errors, intermittent failures, and service troubleshooting across production endpoints.",
    ),
    Chunk(
        "Doc-B",
        "Incident Triage & Support Guide",
        "How engineers fix recurring error incidents, inspect failing requests, and resolve product issues cleanly.",
    ),
    Chunk(
        "Doc-D",
        "Error Handling Best Practices",
        "Return structured fix hints, log every failure code, and add retries for transient product issues.",
    ),
    Chunk(
        "Doc-C",
        "Shard Socket Queue Runbook",
        "ERR-4092 AX-901: flush stale socket queue and reset DB pool immediately.",
    ),
    Chunk(
        "Doc-E",
        "Latency Tuning Checklist",
        "Reduce cold starts, pool idle workers, and warm caches during traffic spikes.",
    ),
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(corpus: list[Chunk], query: str, k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
    docs_tokens = {doc.chunk_id: tokenize(f"{doc.title} {doc.text}") for doc in corpus}
    q_tokens = tokenize(query)
    n_docs = len(corpus)
    avgdl = sum(len(t) for t in docs_tokens.values()) / n_docs

    df: Counter[str] = Counter()
    for tokens in docs_tokens.values():
        for tok in set(tokens):
            df[tok] += 1

    scores: dict[str, float] = {}
    for doc in corpus:
        tokens = docs_tokens[doc.chunk_id]
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for qt in q_tokens:
            if qt not in tf:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            numer = tf[qt] * (k1 + 1.0)
            denom = tf[qt] + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (numer / denom)
        scores[doc.chunk_id] = score
    return scores


# Simulates semantic embeddings: captures broad prose meaning, weak on rare exact codes/SKUs
SEMANTIC_CONCEPTS = {
    "error_concept": {"error", "errors", "fail", "failing", "failure", "failures", "incident", "incidents", "issue", "issues"},
    "fix_concept": {"fix", "resolve", "troubleshooting", "triage", "handling", "steps"},
    "api_product": {"api", "service", "endpoints", "product", "requests", "production"},
}


def concept_vector(text: str) -> Counter[str]:
    toks = [w for w in tokenize(text) if not any(ch.isdigit() for ch in w)]
    vec: Counter[str] = Counter()
    tok_set = set(toks)
    for concept, words in SEMANTIC_CONCEPTS.items():
        hits = len(tok_set & words)
        if hits:
            vec[concept] = float(hits)
    for w in toks:
        vec[f"stem:{w[:4]}"] += 0.2
    return vec


def dense_vector_scores(corpus: list[Chunk], query: str) -> dict[str, float]:
    q_vec = concept_vector(query)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
    scores: dict[str, float] = {}
    for doc in corpus:
        d_vec = concept_vector(f"{doc.title} {doc.text}")
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec[k] * d_vec[k] for k in q_vec)
        scores[doc.chunk_id] = dot / (q_norm * d_norm)
    return scores


def reciprocal_rank_fusion(
    bm25_ranked: list[str], vector_ranked: list[str], k: int = 60
) -> list[tuple[str, float]]:
    rrf: Counter[str] = Counter()
    for rank, cid in enumerate(bm25_ranked, start=1):
        rrf[cid] += 1.0 / (k + rank)
    for rank, cid in enumerate(vector_ranked, start=1):
        rrf[cid] += 1.0 / (k + rank)
    return sorted(rrf.items(), key=lambda x: x[1], reverse=True)


def cross_encoder_rerank(query: str, candidate_ids: list[str], by_id: dict[str, Chunk]) -> list[tuple[str, float]]:
    """Simulates pairwise (query, chunk) cross-attention scoring over top candidates."""
    q_terms = tokenize(query)
    q_codes = [t for t in q_terms if any(ch.isdigit() for ch in t)]
    scored = []
    for cid in candidate_ids:
        doc = by_id[cid]
        d_terms = tokenize(f"{doc.title} {doc.text}")
        d_set = set(d_terms)
        lexical_recall = sum(1 for t in q_terms if t in d_set) / max(1, len(set(q_terms)))
        code_hit = 1.0 if (q_codes and all(c in d_set for c in q_codes)) else 0.0
        exact_pair = 0.25 if " ".join(q_codes) in " ".join(d_terms) else 0.0
        score = min(0.99, 0.25 * lexical_recall + 0.65 * code_hit + exact_pair)
        scored.append((cid, round(score, 3)))
    return sorted(scored, key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    by_id = {c.chunk_id: c for c in CORPUS}
    query = "Fix error issue ERR-4092 SKU AX-901"

    print("=" * 64)
    print(f"QUERY: {query!r}")
    print("=" * 64)

    # 1. Pure Dense Vector Search Alone (Top-2)
    vec_scores = dense_vector_scores(CORPUS, query)
    vec_ranked = [cid for cid, _ in sorted(vec_scores.items(), key=lambda x: x[1], reverse=True)]
    print("\n1. VECTOR-ONLY TOP-2 (Notice exact code MISSED):")
    for rank, cid in enumerate(vec_ranked[:2], 1):
        print(f"   #{rank} {cid} (cos={vec_scores[cid]:.3f}) -> {by_id[cid].title}")
    print(f"   Target Doc-C ('ERR-4092 / AX-901') ranked #{vec_ranked.index('Doc-C') + 1} -> BURIED below Top-2!")

    # 2. BM25 Sparse Keyword Search
    bm_scores = bm25_scores(CORPUS, query)
    bm_ranked = [cid for cid, _ in sorted(bm_scores.items(), key=lambda x: x[1], reverse=True)]
    print("\n2. BM25 KEYWORD RANKING:")
    for rank, cid in enumerate(bm_ranked[:3], 1):
        print(f"   #{rank} {cid} (bm25={bm_scores[cid]:.3f}) -> {by_id[cid].title}")

    # 3. Hybrid Fusion via Reciprocal Rank Fusion (RRF)
    fused = reciprocal_rank_fusion(bm_ranked, vec_ranked, k=60)
    print("\n3. RRF MERGED RANKING (k=60):")
    for rank, (cid, score) in enumerate(fused[:3], 1):
        print(f"   #{rank} {cid} (rrf={score:.4f}) -> {by_id[cid].title}")

    # 4. Cross-Encoder Reranking -> Keep Top-3 Golden Chunks
    top_candidates = [cid for cid, _ in fused]
    reranked = cross_encoder_rerank(query, top_candidates, by_id)
    print("\n4. CROSS-ENCODER RERANKED (Top-3 -> LLM):")
    for rank, (cid, score) in enumerate(reranked[:3], 1):
        print(f"   #{rank} {cid} (relevance={score:.3f}) -> {by_id[cid].title}")
