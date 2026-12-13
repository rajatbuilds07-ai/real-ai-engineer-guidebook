"""
Day 07: Production RAG — Embeddings Under the Hood (L2 Norm, Cosine vs Dot, Matryoshka & Domain Eval)
Run from repo root: python day-07-embeddings-similarity-math/embedding_similarity_demo.py
(Zero external dependencies — standard library only)
"""

import math
import re


def dot_product(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2_norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: list[float]) -> list[float]:
    n = l2_norm(v) or 1.0
    return [x / n for x in v]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return dot_product(normalize(a), normalize(b))


# 1. Unnormalized vectors trap: Long doc has bigger ||v|| (magnitude) than exact match
QUERY_VEC = [0.85, 0.45, 0.20, 0.18]  # ||q|| ~ 1.0

DOCS_UNNORMALIZED = [
    ("Doc-Exact (Short, on-topic)", [0.84, 0.42, 0.18, 0.15]),        # ||v|| ~ 0.97 (high angle match)
    ("Doc-Noise (Long, bloated)", [2.80, 2.90, 0.90, 0.80]),          # ||v|| ~ 4.21 (inflated dot product!)
    ("Doc-OffTopic (Medium)",     [0.40, 0.90, 0.70, 0.60]),
]

# 2. Matryoshka representation simulation: most semantic signal packed in early dims
MATRYOSHKA_DIMS = [16, 8, 4]  # Simulates shrinking 1536 -> 768 -> 256 dims
Q_MAT = [0.72, 0.58, 0.31, 0.22, 0.09, 0.05, 0.04, 0.02, 0.01, -0.02, 0.01, 0.01, 0.02, -0.01, 0.01, 0.00]
CANDIDATES_MAT = {
    "Doc-Relevant": [0.70, 0.56, 0.30, 0.21, 0.08, 0.04, 0.03, 0.02, 0.02, -0.01, 0.00, 0.01, 0.01, -0.01, 0.00, 0.01],
    "Doc-Filler":   [0.10, 0.15, 0.52, 0.48, 0.30, 0.25, 0.19, 0.18, 0.12, 0.14, 0.11, 0.09, 0.08, 0.07, 0.05, 0.04],
}


# 3. Domain + Hinglish eval benchmark: General English vs Domain+Hybrid
DOMAIN_EVAL = [
    ("Hinglish Billing Query", "gst invoice bill bhej do bhai", "Send GST Tax Invoice PDF (Hindi/Eng)", True),
    ("Medical Jargon Query",   "elevated hba1c screening plan", "Diabetes HbA1c Protocol Guide",       True),
    ("Legal SLA Query",        "indemnity cap carve-out clause", "Enterprise SLA Liability Cap Sec 4",  True),
]


def tokenize(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


if __name__ == "__main__":
    print("=" * 68)
    print("DAY 07: L2 NORMALIZATION, COSINE VS DOT & MATRYOSHKA SLICING")
    print("=" * 68)

    print("\n1. UNNORMALIZED DOT PRODUCT (Length bias ranks Noise #1):")
    dot_ranked = sorted(
        [(name, l2_norm(vec), dot_product(QUERY_VEC, vec)) for name, vec in DOCS_UNNORMALIZED],
        key=lambda x: x[2],
        reverse=True,
    )
    for rank, (name, norm, score) in enumerate(dot_ranked, 1):
        print(f"   #{rank} {name:<28} ||v||={norm:.2f}  dot={score:.3f}")

    print("\n2. L2-NORMALIZED + COSINE SIMILARITY (Exact Match wins #1):")
    cos_ranked = sorted(
        [(name, l2_norm(normalize(vec)), cosine_similarity(QUERY_VEC, vec)) for name, vec in DOCS_UNNORMALIZED],
        key=lambda x: x[2],
        reverse=True,
    )
    for rank, (name, norm, score) in enumerate(cos_ranked, 1):
        print(f"   #{rank} {name:<28} ||v||={norm:.2f}  cos={score:.3f}")

    print("\n3. MATRYOSHKA TRUNCATION (Full -> 50% -> 25% dims keeps #1 winner):")
    for d in MATRYOSHKA_DIMS:
        scores = {k: cosine_similarity(Q_MAT[:d], v[:d]) for k, v in CANDIDATES_MAT.items()}
        winner = max(scores, key=scores.get)
        ram_pct = int(d / MATRYOSHKA_DIMS[0] * 100)
        print(f"   dims={d:<2d} ({ram_pct:>3d}% RAM) -> Winner={winner} (rel={scores['Doc-Relevant']:.3f} vs filler={scores['Doc-Filler']:.3f})")

    print("\n4. DOMAIN BENCHMARK CHECK (General English Miss vs Hybrid Keywords):")
    for label, q, doc, _ in DOMAIN_EVAL:
        overlap = tokenize(q) & tokenize(doc)
        print(f"   {label:<24} -> Keyword anchor tokens matched: {sorted(overlap)}")
