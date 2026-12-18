# Run from repo root: python day-11-contextual-retrieval/contextual_chunk_demo.py
"""
Day 11 — Contextual Retrieval & Late Chunking (Stop Orphan Chunks)
100-Day AI Engineer Series (@rajatbuilds.ai)

Demonstrates using pure Python stdlib:
1. Why raw chunking creates "Orphan Chunks" (missing company, quarter, & section header).
2. Fix 1 — Contextual Retrieval: Prepending a 3-part Context Prefix before Vector + BM25 indexing.
3. Fix 2 — Late Chunking: Running full-document token attention first, then mean-pooling slice spans.
4. Prefix Caching math: Caching the shared full-doc prompt cuts LLM enrichment cost ~88%.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class RawChunk:
    chunk_id: str
    doc_title: str
    section: str
    entities: tuple[str, ...]
    text: str


CORPUS: list[RawChunk] = [
    RawChunk(
        chunk_id="acme_chunk_14",
        doc_title="Acme Cloud Corp — Q3 FY26 Earnings Report",
        section="Enterprise Cloud Growth Summary",
        entities=("Acme Cloud", "Q3 FY26", "Enterprise SaaS"),
        text=(
            "Revenue 12% badha driven by annual renewals, "
            "while net dollar retention held steady at 118% across mid-market tiers."
        ),
    ),
    RawChunk(
        chunk_id="novapay_chunk_08",
        doc_title="NovaPay Systems — Q3 FY26 Investor Memo",
        section="Regional Payment Gateway Partnerships",
        entities=("NovaPay Systems", "Q3 FY26", "Payments"),
        text=(
            "Acme Q3 cloud enterprise payouts stayed flat while SaaS gateway fees rose 6% YoY."
        ),
    ),
    RawChunk(
        chunk_id="acme_chunk_03",
        doc_title="Acme Cloud Corp — Q1 FY25 Earnings Report",
        section="Legacy Hardware Divestiture",
        entities=("Acme Cloud", "Q1 FY25", "On-Prem Hardware"),
        text=(
            "Hardware shipments contracted 9% as buyers migrated off legacy boxes "
            "toward managed subscriptions."
        ),
    ),
]

STOPWORDS = {"the", "a", "an", "in", "by", "at", "and", "or", "while", "as", "to", "ki", "se"}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


# Semantic concept axes for deterministic dense cosine scoring
CONCEPT_AXES = [
    ("acme", "cloud"),
    ("novapay", "payments"),
    ("q3", "fy26"),
    ("q1", "fy25"),
    ("enterprise", "saas"),
    ("growth", "summary", "badha", "12", "renewals"),
    ("retention", "118", "tiers", "annual", "driven"),
    ("hardware", "contracted", "legacy", "boxes"),
]


def dense_embed(text: str) -> list[float]:
    toks = Counter(tokenize(text))
    vec = [float(sum(toks[w] for w in axis_words)) for axis_words in CONCEPT_AXES]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def bm25_score(query_tokens: list[str], doc_tokens: list[str], avg_dl: float, df: Counter[str], n_docs: int) -> float:
    k1, b = 1.5, 0.75
    tf = Counter(doc_tokens)
    dl = len(doc_tokens) or 1
    score = 0.0
    for term in set(query_tokens):
        if tf[term] == 0:
            continue
        idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
        denom = tf[term] + k1 * (1.0 - b + b * (dl / avg_dl))
        score += idf * ((tf[term] * (k1 + 1.0)) / denom)
    return score


def build_context_prefix(c: RawChunk) -> str:
    return (
        f"[DOC: {c.doc_title} | SECTION: {c.section} | "
        f"ENTITIES: {', '.join(c.entities)}]"
    )


def evaluate_retrieval(query: str, docs: list[tuple[str, str]], label: str) -> list[tuple[str, float, float, float]]:
    q_toks = tokenize(query)
    q_vec = dense_embed(query)
    tokenized_docs = [(cid, tokenize(text)) for cid, text in docs]
    n_docs = len(tokenized_docs)
    avg_dl = sum(len(toks) for _, toks in tokenized_docs) / n_docs
    df: Counter[str] = Counter()
    for _, toks in tokenized_docs:
        for t in set(toks):
            df[t] += 1

    max_bm25 = 0.001
    raw_bm25: dict[str, float] = {}
    for cid, toks in tokenized_docs:
        s = bm25_score(q_toks, toks, avg_dl, df, n_docs)
        raw_bm25[cid] = s
        if s > max_bm25:
            max_bm25 = s

    results: list[tuple[str, float, float, float]] = []
    for cid, text in docs:
        d_vec = dense_embed(text)
        cos = cosine_sim(q_vec, d_vec)
        bm_norm = raw_bm25[cid] / max_bm25
        hybrid = 0.55 * cos + 0.45 * bm_norm
        results.append((cid, cos, raw_bm25[cid], hybrid))

    results.sort(key=lambda r: r[3], reverse=True)
    print(f"\n=== {label} ===")
    print(f'Query: "{query}"')
    for rank, (cid, cos, bm, hyb) in enumerate(results, start=1):
        status = (
            "TARGET HIT [OK]"
            if cid == "acme_chunk_14" and rank == 1
            else ("ORPHAN RANK DROP [MISS]" if cid == "acme_chunk_14" else "distractor")
        )
        print(f"  #{rank} {cid:<17} | dense_cos={cos:.2f} | bm25={bm:.2f} | hybrid={hyb:.2f} | {status}")
    return results


def simulate_late_chunking(query: str, doc_chunks: list[RawChunk]) -> None:
    """Illustrate Late Chunking: attention runs on full doc tokens before slicing chunk vectors."""
    print("\n=== Demo 2: Late Chunking (Full-Doc Attention Before Slicing) ===")
    target = doc_chunks[0]
    doc_header_vec = dense_embed(f"{target.doc_title} {target.section} {' '.join(target.entities)}")
    raw_slice_vec = dense_embed(target.text)
    # Full-doc token self-attention injects document-level identity into the pooled token span
    pooled = [0.45 * raw + 0.75 * hdr for raw, hdr in zip(raw_slice_vec, doc_header_vec)]
    norm = math.sqrt(sum(v * v for v in pooled)) or 1.0
    late_vec = [v / norm for v in pooled]

    q_vec = dense_embed(query)
    print(f"  Standard Pre-Chunk Embed Cosine(chunk_14, query) : {cosine_sim(q_vec, raw_slice_vec):.2f}  (blind to entity/quarter)")
    print(f"  Late Chunking Pooled Cosine(chunk_14, query)     : {cosine_sim(q_vec, late_vec):.2f}  (identity preserved without LLM prompt)")


def simulate_prefix_caching_cost(num_chunks: int = 50, doc_tokens: int = 6000, suffix_tokens: int = 30) -> None:
    """Compare ingestion LLM token cost with and without Prompt / Prefix Caching."""
    uncached_input = num_chunks * (doc_tokens + suffix_tokens)
    uncached_cost_per_1k = 1.00 / (uncached_input / 1000.0)  # normalized $1.00 baseline doc
    # Cached read billing ~10% on shared doc prefix after 1st chunk populates cache
    cached_effective_tokens = (doc_tokens + suffix_tokens) + (num_chunks - 1) * (doc_tokens * 0.10 + suffix_tokens)
    cached_cost = cached_effective_tokens / 1000.0 * uncached_cost_per_1k
    savings_pct = (1.0 - cached_cost / 1.00) * 100.0

    print(f"\n=== Demo 3: Prefix Caching Cost Math ({num_chunks}-Chunk Report, {doc_tokens:,} Tokens) ===")
    print(f"  Without Prefix Cache : {uncached_input:,} billed input equiv. tokens -> $1.00 baseline/doc")
    print(f"  With Prefix Cache    : {int(cached_effective_tokens):,} billed input equiv. tokens -> ${cached_cost:.2f}/doc (-{savings_pct:.1f}% cost)")


def main() -> None:
    query = "Acme Cloud Q3 FY26 enterprise growth"

    naive_docs = [(c.chunk_id, c.text) for c in CORPUS]
    naive_res = evaluate_retrieval(query, naive_docs, "Demo 1A: Naive Orphan Chunk Indexing (FAIL)")

    enriched_docs = [(c.chunk_id, f"{build_context_prefix(c)}\n{c.text}") for c in CORPUS]
    ctx_res = evaluate_retrieval(query, enriched_docs, "Demo 1B: Contextual Retrieval With Prepended Header (PASS)")

    naive_target = next(r for r in naive_res if r[0] == "acme_chunk_14")
    ctx_target = next(r for r in ctx_res if r[0] == "acme_chunk_14")
    print("\nSummary Comparison:")
    print(f"  acme_chunk_14 Naive Hybrid Score      : {naive_target[3]:.2f} (0 keyword hits on company/quarter -> outranked)")
    print(f"  acme_chunk_14 Contextual Hybrid Score : {ctx_target[3]:.2f} (#1 Exact Hit [OK])")

    simulate_late_chunking(query, CORPUS)
    simulate_prefix_caching_cost()


if __name__ == "__main__":
    main()
